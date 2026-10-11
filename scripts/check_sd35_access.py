import os
import modal

app = modal.App("test-sd35-access")
image = modal.Image.debian_slim().pip_install("huggingface_hub")

@app.function(image=image, secrets=[modal.Secret.from_name("huggingface-secret")])
def check():
    from huggingface_hub import HfApi
    from huggingface_hub import HfApi, hf_hub_download, login
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    try:
        user = api.whoami()
        print("LOGGED_IN_USER_NAME:", user.get("name"))
    except Exception as e:
        print("whoami exception:", e)
    try:
        path = hf_hub_download("stabilityai/stable-diffusion-3.5-medium", "model_index.json", token=token)
        print("SUCCESS: Downloaded gated file:", path)
        return True
    except Exception as e:
        print("CHECK_RESULT_EXCEPTION:", type(e), e)
        return False

@app.local_entrypoint()
def main():
    res = check.remote()
    print("RESULT:", res)
