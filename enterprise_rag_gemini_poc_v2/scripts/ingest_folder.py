import os
import glob
from ui_common.client import ingest_pdf, ingest_text
from rag_engine.config import settings

TENANT = os.getenv("TENANT", settings.DEFAULT_TENANT)
FOLDER = os.getenv("FOLDER", "./docs")

def main():
    paths = []
    paths += glob.glob(os.path.join(FOLDER, "**/*.pdf"), recursive=True)
    paths += glob.glob(os.path.join(FOLDER, "**/*.txt"), recursive=True)
    paths += glob.glob(os.path.join(FOLDER, "**/*.md"), recursive=True)

    total = 0
    for p in paths:
        base = os.path.basename(p)
        if base.lower().endswith(".pdf"):
            with open(p, "rb") as fp:
                res = ingest_pdf(TENANT, base, fp.read())
        else:
            with open(p, "r", encoding="utf-8", errors="ignore") as fp:
                res = ingest_text(TENANT, base, fp.read())
        total += int(res.get("chunks_indexed", 0))
        print("Indexed:", base, res)
    print("Total chunks:", total)

if __name__ == "__main__":
    main()
