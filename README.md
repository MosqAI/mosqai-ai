# mosqai-ai

The MosqAI Shield AI service, run from a shared Docker image. It looks at one
picture, finds mosquitoes and names their genus (AEDES, ANOPHELES, CULEX or
UNKNOWN). It stores nothing and knows nothing about devices or users: that is
`mosqai-backend`'s job.

## Run

1. Put the model files here (they are not in git):
   - `models/pretrained/yolito/best.pt`
   - `models/pretrained/culiconet/culico-net-cls-v1-17.onnx`
2. `docker compose up -d`
3. Check: <http://localhost:8000/health> should show `"models_loaded": true`.

## API

| Route | Body | Returns |
| --- | --- | --- |
| `GET /health` | | status and whether the models are loaded |
| `POST /predict` | multipart field `file` (JPEG, PNG, BMP or WebP, up to 10 MB) | `count` and `detections` (box, scores, `label`, review flags) |

```bash
curl -F "file=@photo.jpg" http://localhost:8000/predict
```

The port is open to this computer only. If the backend runs elsewhere, put both
on a private network rather than exposing this service.

## Known limitations of image `v1`

- An upload that is not a readable picture returns **500** instead of 400
  (`ModuleNotFoundError: pi_heif`). Fix: add `pi-heif` to the image, or catch the
  error around `Image.open`.
- In a small check (9 public photos) *Aedes* was recognised in 2 of 3, while 0 of
  3 *Culex* and 0 of 2 detected *Anopheles* were identified: they came back
  UNKNOWN, mostly read as *Culiseta*. One *Anopheles* photo had no detection. The
  class order matches the model's training file, so this needs evaluation on real
  trap photos before species results are relied on.
- Pictures 1024 px or larger are analysed in overlapping tiles and can count one
  mosquito twice (seen once: 3 reported for 2). The camera's 640x480 pictures are
  not tiled.
