# Deploying the VisionOps demo to Hugging Face Spaces (free CPU)

1. Build the Space folder from the repo root:

       ./space/build_space.sh

2. Create a Space at https://huggingface.co/new-space
   - Owner: your account · Name: `visionops`
   - SDK: **Gradio** · Hardware: **CPU basic (free)** · Visibility: Public

3. Upload `space/dist/` (the model is ~38 MB, so use the CLI, which handles large files):

       pip install -U "huggingface_hub[cli]"
       hf auth login            # paste a write token from huggingface.co/settings/tokens
       hf upload <your-username>/visionops space/dist . --repo-type space

4. Wait for the build (2–4 minutes), open the Space and run the sample clip.

5. Put the Space URL on phanova.in (Lab card → "Try it") and in the repo README.

Notes
- No secrets are needed: the demo calls no paid APIs, so there's no cost risk.
- Free Spaces sleep after ~48 h without visitors; the first visit after that takes ~30 s to wake.
- Analysis runs one job at a time (queue), about 8 frames per second of video, up to 12 s.
