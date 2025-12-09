import os
from ultralytics import YOLO


def train(
    data_yaml='data.yaml',
    model='yolov8n.pt',
    epochs=100,
    batch=4,
    imgsz=960,
    project='runs/train',
    name='electronics_exp'
):
    yolo = YOLO(model)

    yolo.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=project,
        name=name,
        exist_ok=True,
        workers=0
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data.yaml')
    parser.add_argument('--model', default='yolov8n.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--project', default='runs/train')
    parser.add_argument('--name', default='electronics_exp')
    args = parser.parse_args()

    train(
        data_yaml=args.data,
        model=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name
    )
