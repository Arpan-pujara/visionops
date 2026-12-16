Raw data sources (tracked by DVC, not git). Each source is a directory with an Ultralytics
`data.yaml` + `images/` + `labels/`, e.g.

    data/raw/base/            # seed dataset (e.g. COCO subset or your own CCTV frames)
    data/raw/cvat/project_12/task_101/   # pulled by training/cvat_pull.py

After adding data:  dvc add data/raw && git add data/raw.dvc && dvc push
