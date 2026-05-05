import express from 'express';
import cors from 'cors';
import multer from 'multer';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 5000;

app.use(cors());
app.use(express.json({ limit: '50mb' }));

const uploadsDir = path.join(__dirname, '../uploads');
if (!fs.existsSync(uploadsDir)) {
  fs.mkdirSync(uploadsDir, { recursive: true });
}

app.post('/api/save-image', (req, res) => {
  try {
    const { imageData } = req.body;

    if (!imageData) {
      return res.status(400).json({ error: '没有图片数据' });
    }

    const base64Data = imageData.replace(/^data:image\/png;base64,/, '');
    const filename = `waveform-${Date.now()}.png`;
    const filepath = path.join(uploadsDir, filename);

    fs.writeFileSync(filepath, base64Data, 'base64');

    res.json({
      success: true,
      imageUrl: `/api/image/${filename}`,
      message: '图片保存成功'
    });

  } catch (error) {
    console.error('保存图片时出错:', error);
    res.status(500).json({ error: '保存图片时出错: ' + error.message });
  }
});

app.get('/api/image/:filename', (req, res) => {
  const imagePath = path.join(uploadsDir, req.params.filename);

  if (!fs.existsSync(imagePath)) {
    return res.status(404).json({ error: '图片不存在' });
  }

  res.sendFile(imagePath);
});

app.listen(PORT, () => {
  console.log(`后端服务运行在 http://localhost:${PORT}`);
});
