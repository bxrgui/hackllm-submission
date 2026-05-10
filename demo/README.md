# Refusal Probe - Live Demo

Live inference demo for the mechanistic interpretability hackathon presentation. Two components: a FastAPI server running on the cluster GPU pod (Gemma 4-31B-it inference + probe) and a Streamlit frontend running locally.

## Setup

### 1. Start the server on the cluster

```bash
kubectl -n runai-hackathon-mechhack-mguelzim exec -it dev-pod -- bash
cd /scratch/guelzim && AIAAS_KEY=<your-key> python server.py
```

The server loads the model (~2 min), then listens on port 8000.

### 2. Port-forward (in another terminal, local)

```bash
kubectl -n runai-hackathon-mechhack-mguelzim port-forward dev-pod 8000:8000
```

### 3. Run the Streamlit frontend (in another terminal, local)

```bash
pip install streamlit requests
streamlit run app.py
```

Opens at http://localhost:8501.

## Endpoints

- `GET /health` - server status check
- `POST /probe` - probe a prompt for refusal probability + per-token attribution
- `POST /edit` - rewrite trigger tokens via MiniMax-M2.7
- `POST /probe_and_edit` - probe, auto-edit, re-probe, return comparison

## Files on the cluster

- `/data/Gemma-4-31B-it` - model weights
- `/scratch/guelzim/submission/refusal_gemma_probe.pkl` - trained LogisticRegressionCV
- `/scratch/guelzim/submission/refusal_gemma_scaler.pkl` - StandardScaler
- `/scratch/guelzim/refusal_direction_l40.pt` - refusal direction vector (key: `refusal_dir_l40`)
- `/scratch/mechhack/starter_code/chunked_sdpa.py` - chunked SDPA for Gemma 4 (head_dim=512)

## Notes

- Prompts are truncated to 2048 tokens to avoid OOM.
- The server clears GPU cache between requests.
- The "Live Flip" tab makes three forward passes (probe original + edit + probe edited), so it takes ~30-60s.
- If you get OOM errors, restart the server (the error is caught and returned cleanly, the server stays up).
