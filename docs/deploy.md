# Deployment (public demo)

This guide puts the app on the internet as a **demo for fake documents**. Read the first section before you start.

## Read this first

- **Anyone can create an account**, and each person only sees their own documents. But the demo link uses plain `http`, so a password can be read by someone on the same network. Tell people **not to reuse a real password**.
- So use it for **sample documents only**. Never upload real people's documents to a public demo.
- Setting `DEMO_MODE=1` shows a yellow notice at the top of every page that says this.
- Data lives inside the running container (SQLite in `/tmp`). It is **lost whenever the service restarts**, which is fine for a demo.
- Real use needs https (then set `COOKIE_SECURE=1`) and roles first (see the roadmap in the README).

## What is deployed

One container image, described by the `Dockerfile` in the project folder:

- Python 3.12, Tesseract OCR and Poppler (for PDFs)
- the packages in `requirements-deploy.txt`, and TensorFlow for the document-type model
- the `api/`, `extraction/` and `frontend/` folders
- the model file, downloaded while the image is built

Without the model the app still works: it works out the type from the words on the page, and says so.

## Step 1: make the model downloadable

The model file is not in the repository, so the build downloads it from a GitHub release.

1. On GitHub open your repository, then **Releases**, then **Draft a new release**.
2. Choose **Create new tag** and type `model-v1`.
3. Attach `models/transfer_model_phase25.keras` from your computer (about 26 MB).
4. Press **Publish release**.

The `Dockerfile` already points to
`https://github.com/adars904/intelligent-document-processing-system/releases/download/model-v1/transfer_model_phase25.keras`.
If you use another tag or file name, change `MODEL_URL` in the `Dockerfile`.

## Option A: Google Cloud Run

Runs the container only when someone opens the page, and stops it afterwards. It has a free monthly allowance, but a
Google Cloud billing account (with a card) is required. Check the current limits on the Cloud Run pricing page.

1. Install the [gcloud CLI](https://cloud.google.com/sdk/docs/install) and sign in: `gcloud auth login`
2. Choose your project: `gcloud config set project YOUR_PROJECT_ID`
3. Switch on the services once:
   ```
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```
4. From the project folder, build and deploy:
   ```
   gcloud run deploy docai --source . --region asia-south1 --memory 2Gi --cpu 2 --max-instances 1 --timeout 300 --allow-unauthenticated --set-env-vars DEMO_MODE=1
   ```
5. The command prints a link ending in `.run.app`. Open it.

Notes:

- `--max-instances 1` keeps one copy running, because the SQLite file lives inside that copy.
- `--memory 2Gi` is a starting point for TensorFlow. If the logs show the container ran out of memory, use `4Gi`.
- The first visit after a quiet period takes longer, because the container starts and TensorFlow loads.
- Deploy again with the same command after you change the code.
- To remove it: `gcloud run services delete docai --region asia-south1`

## Option B: any server with Docker

For a small server you rent (a VPS). It needs about 2 GB of memory with TensorFlow.

```
git clone https://github.com/adars904/intelligent-document-processing-system.git
cd intelligent-document-processing-system
docker build -t docai .
docker run -d --name docai --restart unless-stopped -p 80:8080 -e DEMO_MODE=1 docai
```

Open `http://YOUR_SERVER_IP/`. To **keep accounts and documents when you update the app**, store them in a folder on the
server instead of inside the container:

```
mkdir -p ~/docai-data
sudo chown 1000:1000 ~/docai-data
docker run -d --name docai --restart unless-stopped -p 80:8080 -e DEMO_MODE=1 \
  -e DATABASE_URL=sqlite:////data/docai.db -e UPLOAD_DIR=/data/uploads -v ~/docai-data:/data docai
```

To update later: `git pull`, `docker build -t docai .`, `docker rm -f docai`, then the same `docker run` line.

For a server with less memory, build without TensorFlow:
`docker build --build-arg INSTALL_TENSORFLOW=0 -t docai .` (the type is then worked out from the words).

For `https://`, put a small web server such as Caddy in front of it.

### Example: an Azure virtual machine (Azure for Students)

This is how the demo was put online. Azure for Students gives US$100 of credit without a card, to a student with a school
account. Check Azure's current pages for limits and prices.

1. In the Azure portal open **Virtual machines**, then **Create**, then **Azure virtual machine**.
2. **Image:** Ubuntu Server 24.04 LTS, x64. **Size:** at least 4 GiB of memory (the demo used `B2s_v2`: 2 vCPUs, 8 GiB, about
   US$70 a month if it runs all the time). **Authentication:** SSH public key (download the `.pem` file when asked).
   **Inbound ports:** SSH (22) and HTTP (80).
3. Student subscriptions only allow some regions. If validation says a region is disallowed, choose another region.
   If a size says it is not supported in zone 1, set **Availability options** to **No infrastructure redundancy required**.
4. Connect: `ssh -i path/to/key.pem azureuser@VM_IP`
5. Install Docker: `curl -fsSL https://get.docker.com | sudo sh`
6. Run the commands of Option B above, with `sudo` before each `docker` command.
7. Open `http://VM_IP/`.

To save credit, **Stop** the VM in the portal when nobody needs the demo and check that the status says *Stopped
(deallocated)*. The container starts again by itself when the VM starts. The public IP address can change after a restart
unless you make it static.

## Option C: Render free plan (limited)

Render can build from the `Dockerfile`. The free plan has 512 MB of memory and a very small share of a CPU, so
TensorFlow will not fit and reading is slow. Build without it (build argument `INSTALL_TENSORFLOW=0`; see Render's
Docker documentation for how to set build arguments). A free service also goes to sleep after 15 minutes without visitors.

## Check that it works

1. Open `YOUR_LINK/health`. You should see `"status":"ok"`. `"model_found":true` means the model was downloaded.
2. Open `YOUR_LINK/`. The yellow demo notice should be at the top.
3. Upload a sample document. To make some: `python evaluation/gen_testdata.py out 1`, then use the files in `out/`.

## Settings

| Variable | Meaning | Default in the image |
|---|---|---|
| `DEMO_MODE` | `1` shows the demo notice | off |
| `COOKIE_SECURE` | `1` once the site runs on https; the sign-in cookie is then only sent over https | off |
| `PORT` | Port the app listens on. Cloud Run sets it | `8080` |
| `DATABASE_URL` | Where results are stored | `sqlite:////tmp/docai.db` |
| `UPLOAD_DIR` | Where uploaded files are saved | `/tmp/uploads` |
| `MODEL_PATH` | Where the model file is | `models/transfer_model_phase25.keras` |

## What was tested

The image was built and run on an Azure virtual machine (Ubuntu 24.04, x64). The health page reported
`"model_found":true`, and creating accounts, uploading a document and keeping each person's documents private were
checked in a browser. Cloud Run and Render were not tried, so those steps may need small changes. If a build fails, the
error message names the line of the `Dockerfile`.
