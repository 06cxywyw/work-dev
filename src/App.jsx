import { useState, useRef, useEffect } from 'react'
import './App.css'

function App() {
  const [isRecording, setIsRecording] = useState(false)
  const [audioBlob, setAudioBlob] = useState(null)
  const [transcribedText, setTranscribedText] = useState('')
  const [enhancedPrompt, setEnhancedPrompt] = useState('')
  const [animalDetected, setAnimalDetected] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [loading, setLoading] = useState(false)
  const [loadingStep, setLoadingStep] = useState('')
  const [error, setError] = useState(null)
  const [modelsLoaded, setModelsLoaded] = useState(false)

  const mediaRecorderRef = useRef(null)
  const audioChunksRef = useRef([])
  const fileInputRef = useRef(null)

  const checkModelsStatus = async () => {
    try {
      const response = await fetch('/api/health')
      const data = await response.json()
      setModelsLoaded(data.models_loaded)

      // 如果模型未加载,自动触发加载
      if (!data.models_loaded) {
        loadModels()
      }

      return data.models_loaded
    } catch (err) {
      console.error('无法连接到AI服务:', err)
      setError('无法连接到AI服务,请确保Python服务器正在运行')
      return false
    }
  }

  const loadModels = async () => {
    setLoading(true)
    setLoadingStep('正在加载AI模型...')
    setError(null)

    try {
      const response = await fetch('/api/load-models', {
        method: 'POST',
      })

      const data = await response.json()

      if (response.ok) {
        setModelsLoaded(true)
        setLoadingStep('')
      } else {
        setError(data.message || '模型加载失败')
      }
    } catch (err) {
      setError('无法连接到AI服务,请确保Python服务器正在运行 (端口5001)')
    } finally {
      setLoading(false)
    }
  }

  // 组件加载时检查模型状态
  useEffect(() => {
    checkModelsStatus()
  }, [])

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      mediaRecorderRef.current = new MediaRecorder(stream)
      audioChunksRef.current = []

      mediaRecorderRef.current.ondataavailable = (event) => {
        audioChunksRef.current.push(event.data)
      }

      mediaRecorderRef.current.onstop = () => {
        const blob = new Blob(audioChunksRef.current, { type: 'audio/wav' })
        setAudioBlob(blob)
        convertSpeechToImage(blob)
        stream.getTracks().forEach(track => track.stop())
      }

      mediaRecorderRef.current.start()
      setIsRecording(true)
      setError(null)
    } catch (err) {
      setError('无法访问麦克风: ' + err.message)
    }
  }

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop()
      setIsRecording(false)
    }
  }

  const handleFileUpload = (event) => {
    const file = event.target.files[0]
    if (file) {
      setAudioBlob(file)
      convertSpeechToImage(file)
    }
  }

  const convertSpeechToImage = async (blob) => {
    const loaded = await checkModelsStatus()
    if (!loaded) {
      setError('AI模型未加载')
      return
    }

    setLoading(true)
    setError(null)
    setImageUrl(null)
    setTranscribedText('')
    setEnhancedPrompt('')
    setAnimalDetected(null)

    try {
      setLoadingStep('正在处理音频...')

      // 将音频转换为WAV格式
      const audioContext = new (window.AudioContext || window.webkitAudioContext)()
      const arrayBuffer = await blob.arrayBuffer()
      const audioBuffer = await audioContext.decodeAudioData(arrayBuffer)

      // 转换为16kHz单声道WAV
      const wavBlob = await audioBufferToWav(audioBuffer)

      const formData = new FormData()
      formData.append('audio', wavBlob, 'audio.wav')

      setLoadingStep('正在识别语音...')

      const response = await fetch('/api/speech-to-image', {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (response.ok) {
        setTranscribedText(data.text)
        setEnhancedPrompt(data.enhanced_prompt)
        setAnimalDetected(data.animal_detected)
        setLoadingStep('正在生成图片...')
        setTimeout(() => {
          setImageUrl(data.image_url)
          setLoadingStep('')
        }, 500)
      } else {
        setError(data.error || '转换失败')
      }
    } catch (err) {
      setError('处理失败: ' + err.message)
    } finally {
      setLoading(false)
    }
  }

  const audioBufferToWav = (audioBuffer) => {
    return new Promise((resolve) => {
      const numberOfChannels = 1
      const sampleRate = 16000
      const format = 1
      const bitDepth = 16

      const offlineContext = new OfflineAudioContext(
        numberOfChannels,
        audioBuffer.duration * sampleRate,
        sampleRate
      )

      const source = offlineContext.createBufferSource()
      source.buffer = audioBuffer
      source.connect(offlineContext.destination)
      source.start()

      offlineContext.startRendering().then((renderedBuffer) => {
        const samples = renderedBuffer.getChannelData(0)
        const buffer = new ArrayBuffer(44 + samples.length * 2)
        const view = new DataView(buffer)

        const writeString = (offset, string) => {
          for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i))
          }
        }

        writeString(0, 'RIFF')
        view.setUint32(4, 36 + samples.length * 2, true)
        writeString(8, 'WAVE')
        writeString(12, 'fmt ')
        view.setUint32(16, 16, true)
        view.setUint16(20, format, true)
        view.setUint16(22, numberOfChannels, true)
        view.setUint32(24, sampleRate, true)
        view.setUint32(28, sampleRate * numberOfChannels * (bitDepth / 8), true)
        view.setUint16(32, numberOfChannels * (bitDepth / 8), true)
        view.setUint16(34, bitDepth, true)
        writeString(36, 'data')
        view.setUint32(40, samples.length * 2, true)

        let offset = 44
        for (let i = 0; i < samples.length; i++) {
          const s = Math.max(-1, Math.min(1, samples[i]))
          view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true)
          offset += 2
        }

        resolve(new Blob([buffer], { type: 'audio/wav' }))
      })
    })
  }

  const downloadImage = () => {
    if (imageUrl) {
      const link = document.createElement('a')
      link.href = imageUrl
      link.download = 'ai-generated-image.png'
      link.click()
    }
  }

  return (
    <div className="app">
      <div className="container">
        <h1 className="title">🎤 语音转图片 AI</h1>
        <p className="subtitle">说出你的想法,AI为你生成图片</p>

        {!modelsLoaded && (
          <div className="warning-box">
            <p><strong>⚠️ AI模型未加载</strong></p>
            <p>首次使用需要加载Whisper和Stable Diffusion模型</p>
            <button className="btn btn-warning" onClick={loadModels} disabled={loading}>
              {loading ? '加载中...' : '加载AI模型'}
            </button>
          </div>
        )}

        <div className="controls">
          <div className="button-group">
            {!isRecording ? (
              <button
                className="btn btn-primary"
                onClick={startRecording}
                disabled={!modelsLoaded || loading}
              >
                🎤 开始录音
              </button>
            ) : (
              <button className="btn btn-danger" onClick={stopRecording}>
                ⏹️ 停止录音
              </button>
            )}

            <button
              className="btn btn-secondary"
              onClick={() => fileInputRef.current?.click()}
              disabled={!modelsLoaded || loading}
            >
              📁 上传音频
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*"
              onChange={handleFileUpload}
              style={{ display: 'none' }}
            />
          </div>

          {isRecording && (
            <div className="recording-indicator">
              <span className="pulse"></span>
              正在录音...
            </div>
          )}
        </div>

        {loading && (
          <div className="loading">
            <div className="spinner"></div>
            <p>{loadingStep}</p>
          </div>
        )}

        {error && (
          <div className="error">
            {error}
          </div>
        )}

        {transcribedText && (
          <div className="transcription">
            <h3>📝 识别的文字:</h3>
            <p className="text-content">{transcribedText}</p>

            {animalDetected && (
              <div className="animal-detection">
                <p><strong>🐾 检测到动物:</strong> {animalDetected}</p>
              </div>
            )}

            {enhancedPrompt && (
              <div className="enhanced-prompt">
                <p><strong>✨ 增强提示词:</strong></p>
                <p className="text-content">{enhancedPrompt}</p>
              </div>
            )}
          </div>
        )}

        {imageUrl && (
          <div className="result">
            <h2>🎨 AI生成的图片</h2>
            <img src={imageUrl} alt="AI生成的图片" className="generated-image" />
            <button className="btn btn-success" onClick={downloadImage}>
              💾 下载图片
            </button>
          </div>
        )}

        <div className="info-section">
          <h3>💡 使用说明</h3>
          <ol>
            <li>首次使用需要点击"加载AI模型"(需要下载约10GB模型文件)</li>
            <li>点击"开始录音"说出你想要的图片描述</li>
            <li>或者上传已有的音频文件</li>
            <li>AI会自动识别语音并生成对应的图片</li>
          </ol>
        </div>
      </div>
    </div>
  )
}

export default App
