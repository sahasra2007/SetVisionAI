# GitHub repository setup — SetVisionAi

## 1. Repository metadata

**Description (paste into GitHub → About → Edit):**

AI-powered film set design studio that turns hand-drawn sketches into cinematic renders and supports 3D layouts, walkthroughs, camera planning and review.

**Topics:** `python`, `generative-ai`, `stable-diffusion`, `controlnet`, `gradio`, `computer-vision`, `3d-visualization`, `film-production`, `image-to-3d`, `google-colab`

**Website:** leave blank unless you have a persistent public URL. `gradio.live` demo links are temporary.

**README:** included in the root folder as `README.md` and automatically displayed by GitHub after upload.

**License:** leave unselected until the team decides the distribution terms; source code/model/image licenses can differ.

## 2. Upload using VS Code terminal

Open the folder containing `app.py` in VS Code and run one command at a time:

```bash
git init
git add .
git status
git commit -m "Initial commit: SetVisionAI application"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/SetVisionAi.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username or organization name.

If you created the GitHub repository with an initial README, gitignore or license, you should not force-push over those commits. Instead, reconcile the existing remote branch (for example by cloning first and copying the project files into the clone).

If `git commit` requests your identity, set `git config --global user.name "YOUR_DISPLAY_NAME"` and `git config --global user.email "YOUR_GITHUB_EMAIL"` before committing. Do not paste private credentials or GitHub tokens into chat.

If the remote is already configured, inspect it using `git remote -v`. Use `git remote set-url origin <correct-url>` rather than adding a second origin.

## 3. GitHub website finishing steps

1. On your repository homepage, select **About → Edit** (gear icon).
2. Paste the description and add the topics shown above.
3. Leave Website blank unless you have a stable hosted URL.
4. Click Save changes.
5. Refresh the page and confirm you see `app.py`, `setd/`, `examples/`, `tests/`, `colab_setd.ipynb`, and the README preview.

## 4. Future updates

```bash
git add .
git commit -m "Update SetVisionAI"
git push
```

Do not commit Hugging Face tokens, optional API keys, private reports, downloaded model weights or rendered files with private information.
