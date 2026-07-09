from fastapi import FastAPI, File, UploadFile, HTTPException
import io
import uvicorn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
import soundfile as sf



class CheckAudio(nn.Module):
    def __init__(self,):
      super().__init__()
      self.first = nn.Sequential(
          nn.Conv2d(1, 16, kernel_size=3, padding=1),
          nn.ReLU(),
          nn.MaxPool2d(2),
          nn.Conv2d(16, 32, kernel_size=3, padding=1),
          nn.ReLU(),
          nn.MaxPool2d(2),
          nn.AdaptiveAvgPool2d((8, 8))
      )
      self.second = nn.Sequential(
          nn.Flatten(),
          nn.Linear(32 * 8 * 8, 128),
          nn.ReLU(),
          nn.Linear(128, 35)
      )

    def forward(self, x):
      x = x.unsqueeze(1)
      x = self.first(x)
      x = self.second(x)
      return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_app = FastAPI()
model = CheckAudio()
model.load_state_dict(torch.load("audio_model.pth", map_location=device))
model.to(device)
model.eval()

transform = T.MelSpectrogram(
    sample_rate=16000,
    n_mels=64
)

max_len = 81

label = [
    'backward', 'bed', 'bird', 'cat', 'dog', 'down',
    'eight', 'five', 'follow', 'forward', 'four', 'go',
    'happy', 'house', 'learn', 'left', 'marvin', 'nine',
    'no', 'off', 'on', 'one', 'right', 'seven', 'sheila',
    'six', 'stop', 'three', 'tree', 'two', 'up', 'visual',
    'wow', 'yes', 'zero'
]

index_to_label = {ind: lab for ind, lab in enumerate(label)}


@audio_app.post("/predict")
async def predict(audio: UploadFile = File(...)):
    try:
        audio_bytes = await audio.read()
        if len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="No audio uploaded")
        waveform, sample_rate = sf.read(io.BytesIO(audio_bytes))
        waveform = torch.tensor( waveform,dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.T
        if sample_rate != 16000:
            resample = T.Resample(sample_rate,16000)
            waveform = resample(waveform)
        spec_audio = transform(waveform).squeeze(0)
        if spec_audio.shape[1] > max_len:
            spec_audio = spec_audio[:, :max_len]
        if spec_audio.shape[1] < max_len:
            pad_len = max_len - spec_audio.shape[1]
            spec_audio = F.pad( spec_audio,(0, pad_len) )
        spec_audio = spec_audio.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(spec_audio)
            pred = output.argmax(dim=1).item()

        return {"answer": label[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__": uvicorn.run(audio_app, host="127.0.0.1",port=8067)