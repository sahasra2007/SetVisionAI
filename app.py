"""Web app launcher.

  python app.py --share --preload                 # Colab / quick demo (temporary public link)
  python app.py --host 0.0.0.0 --port 7860 --auth studio:change-me --preload     # on a server

Environment variables work too: SETD_AUTH=user:password, GRADIO_SERVER_NAME, GRADIO_SERVER_PORT.
"""
import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keeps download bars out of the Render progress box

from setd.ui import build_ui  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--controlnet", default="scribble", help="default sketch model: scribble | mlsd | lineart | canny | depth, or a folder of your fine-tuned ControlNet (e.g. runs/cn1/final)")
ap.add_argument("--sam", default=None, help="path to a SAM checkpoint for click-to-segment region editing")
ap.add_argument("--store", default=os.environ.get("SETD_STORE", "store"), help="folder for saved renders and reviews")
ap.add_argument("--share", action="store_true", help="temporary public gradio.live link (quick demos; not for production)")
ap.add_argument("--preload", action="store_true", help="download and load the models BEFORE opening the app (first Render is then quick)")
ap.add_argument("--host", default=None, help="0.0.0.0 to accept outside connections (default: Gradio's choice / GRADIO_SERVER_NAME)")
ap.add_argument("--port", type=int, default=None, help="default 7860 (or GRADIO_SERVER_PORT)")
ap.add_argument("--auth", default=os.environ.get("SETD_AUTH"), help="user:password; asks everyone for a login (one shared account)")
args = ap.parse_args()

if __name__ == "__main__":
    demo = build_ui(store_dir=args.store, default_model=args.controlnet, sam=args.sam, preload=args.preload)
    try:
        demo = demo.queue(default_concurrency_limit=1)  # one render at a time per GPU; others wait in line
    except TypeError:
        demo = demo.queue()
    auth = tuple(args.auth.split(":", 1)) if args.auth and ":" in args.auth else None
    demo.launch(server_name=args.host, server_port=args.port, auth=auth, share=args.share, show_error=True, **getattr(demo, "setd_launch", {}))
