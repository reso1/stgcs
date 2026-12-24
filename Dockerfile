# ST-GCS, branch "iros" (IROS 2025), CPU only and without a MOSEK licence.
#
# Build (from the repository root):
#   docker build -t stgcs-iros .
# Demo: 108 instances of the paper (Fig. 4, PBS+ST-GCS, 1 to 3 robots), compared
# with the results saved in data/, about 3 minutes with 2 CPUs:
#   docker run --rm stgcs-iros
# All 360 instances (hours), results written to ./out:
#   mkdir -p out && chmod 777 out
#   docker run --rm -v "$PWD/out:/out" stgcs-iros \
#     python docker/run_benchmark.py --robots 1-10 --seeds 0-11 --jobs 2 \
#       --timeout 750 --out /out/pbs.jsonl
#   docker run --rm -v "$PWD/out:/out" stgcs-iros \
#     python docker/compare.py /out/pbs.jsonl
# One instance, all pairs of the returned plans tested with the authors' own
# collision_checking (about one minute):
#   docker run --rm -e PYTHONHASHSEED=0 stgcs-iros python docker/overlap_example.py
# Case studies of Fig. 7(a) and Fig. 8(a):
#   docker run --rm stgcs-iros python docker/run_cases.py
FROM python:3.12-slim-bookworm

# Shared libraries that the Drake wheel loads.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libegl1 libgl1 libglib2.0-0 libsm6 libx11-6 libxext6 libxrender1 \
 && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 60 -r /opt/requirements.txt

WORKDIR /opt/stgcs
COPY . .

ENV PYTHONPATH=/opt/stgcs PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg MPLCONFIGDIR=/home/runner/.mpl DRAKE_NUM_THREADS=1 OMP_NUM_THREADS=1

RUN useradd --create-home runner
USER runner
CMD ["bash", "docker/run_demo.sh"]
