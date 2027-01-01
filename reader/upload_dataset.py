"""Create a PRIVATE Kaggle dataset from local files (Kaggle REST: blobs/upload -> PUT -> datasets/create/new).
    python reader/upload_dataset.py OWNER/SLUG "Title" LICENSE FILE [FILE ...]
The API token is added by the environment's proxy; nothing secret is read or printed here.
"""
import json, os, subprocess, sys, time
ref, title, lic, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
owner, slug = ref.split("/")


def api(path, body):
    r = subprocess.run(["curl", "-sS", "-m", "300", "-X", "POST", f"https://www.kaggle.com/api/v1/{path}", "-H",
                        "Content-Type: application/json", "--data-binary", "@-"], input=json.dumps(body), capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        sys.exit(f"{path}: {r.stdout[:400]} {r.stderr[:300]}")


tokens = []
for f in files:
    info = api("blobs/upload", dict(type="dataset", name=os.path.basename(f), contentLength=os.path.getsize(f),
                                    contentType="application/octet-stream", lastModifiedEpochSeconds=int(os.path.getmtime(f))))
    if "token" not in info:
        sys.exit(f"blobs/upload refused: {str(info)[:400]}")
    r = subprocess.run(["curl", "-sS", "-m", "1800", "-X", "PUT", "-H", "Content-Type: application/octet-stream", "--upload-file", f,
                        "-o", "/dev/null", "-w", "%{http_code}", info["createUrl"].replace("https://www.googleapis.com/", "https://storage.googleapis.com/")], capture_output=True, text=True)
    print(os.path.basename(f), "upload HTTP", r.stdout, r.stderr[:200], flush=True)
    tokens.append(dict(token=info["token"]))
res = api("datasets/create/new", dict(ownerSlug=owner, slug=slug, title=title, licenseName=lic, isPrivate=True,
                                      convertToCsv=False, categoryIds=[], files=tokens))
print(json.dumps(res)[:600])
