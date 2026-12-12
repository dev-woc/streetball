"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from streetball.env import gpu_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="streetball")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check the GPU environment")

    s = sub.add_parser("sample", help="sample frames from game videos for labeling")
    s.add_argument("videos", nargs="+", type=Path)
    s.add_argument("--out", type=Path, default=Path("data/frames"))
    s.add_argument("-n", type=int, default=150, help="frames per video")
    s.add_argument("--seed", type=int, default=0)

    b = sub.add_parser("baseline", help="run a YOLO model over frames, score vs labels")
    b.add_argument("frames", type=Path)
    b.add_argument("--weights", default="yolo11n.pt")
    b.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="label dir mirroring frames/ (default: .txt next to each image)",
    )
    b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--out", type=Path, default=Path("results/baseline.json"))

    i = sub.add_parser("import-labels", help="rewrite external YOLO labels into project ids")
    i.add_argument("src", type=Path, help="label dir of the external dataset")
    i.add_argument("dst", type=Path)
    i.add_argument(
        "--names", required=True, help="the dataset's class names in id order, comma-separated"
    )

    ig = sub.add_parser("ingest", help="validate and copy raw game footage (FR-1)")
    ig.add_argument("videos", nargs="+", type=Path)
    ig.add_argument("--dest", type=Path, default=Path("data/raw"))

    cv = sub.add_parser("coverage", help="report filming coverage vs the M1 spec")
    cv.add_argument("--root", type=Path, default=Path("data/raw"))

    t = sub.add_parser("train", help="fine-tune YOLO on a project-class dataset")
    t.add_argument("data", type=Path, help="Ultralytics dataset yaml")
    t.add_argument("--model", default="weights/yolo11n.pt")
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--name", default="ebard_yolo11n_640")
    t.add_argument("--seed", type=int, default=0)

    tr = sub.add_parser("track", help="run the ByteTrack player tracker over a detections MOT file")
    tr.add_argument("--dets", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--ball-dets", type=Path, default=None)
    tr.add_argument("--ball-out", type=Path, default=None)
    tr.add_argument("--frame-rate", type=float, default=30.0)
    tr.add_argument("--track-buffer", type=int, default=30)
    tr.add_argument("--high-thresh", type=float, default=0.5)
    tr.add_argument("--low-thresh", type=float, default=0.1)
    tr.add_argument("--new-track-thresh", type=float, default=0.6)
    tr.add_argument("--max-gap", type=int, default=10, help="ball: frames to predict through")

    te = sub.add_parser("track-eval", help="score tracker output against ground truth (MOT files)")
    te.add_argument("--gt", type=Path, required=True)
    te.add_argument("--pred", type=Path, required=True)
    te.add_argument("--fps", type=float, default=None, help="needed for IDSW per minute")
    te.add_argument("--label", default="UNLABELLED - not a reported result")

    ev = sub.add_parser("events", help="detect shots, rebounds and possession changes (M3 v0)")
    ev.add_argument("--players", type=Path, required=True, help="player tracks, MOT file")
    ev.add_argument("--ball", type=Path, required=True, help="ball tracks, MOT file")
    ev.add_argument("--hoop", required=True, help="hoop box as x1,y1,x2,y2 pixels")
    ev.add_argument("--fps", type=float, default=30.0)
    ev.add_argument("--out", type=Path, default=Path("results/events"))

    args = parser.parse_args(argv)
    if args.cmd == "track" and (args.ball_dets is None) != (args.ball_out is None):
        parser.error("--ball-dets and --ball-out must be given together")

    if args.cmd == "doctor":
        report = gpu_report()
        print(json.dumps(report.as_dict(), indent=2))
        return 0 if report.cuda_available and report.matmul_ok else 1
    if args.cmd == "sample":
        from streetball.sample import sample_video

        for v in args.videos:
            rows = sample_video(v, args.out, args.n, args.seed)
            print(f"{v.name}: {len(rows)} frames -> {args.out / v.stem}")
        return 0
    if args.cmd == "baseline":
        from streetball.baseline import run

        print(
            json.dumps(
                run(args.frames, args.weights, args.labels, args.imgsz, out=args.out), indent=2
            )
        )
        return 0
    if args.cmd == "import-labels":
        from streetball.importer import convert_labels

        counts = convert_labels(args.src, args.dst, args.names.split(","))
        print(json.dumps(dict(counts)))
        return 0
    if args.cmd == "ingest":
        from streetball.ingest import ingest_paths

        results = ingest_paths(args.videos, args.dest)
        print(json.dumps([r.as_dict() for r in results], indent=2))
        return 0 if all(r.accepted for r in results) else 1
    if args.cmd == "coverage":
        from streetball.coverage import build_report

        cov_report = build_report(args.root)
        print(json.dumps(cov_report.as_dict(), indent=2))
        for note in cov_report.notes:
            print(f"NOTE: {note}", file=sys.stderr)
        return 0 if cov_report.filming_started and all(cov_report.checks.values()) else 1
    if args.cmd == "train":
        from streetball.train import train

        out = train(
            args.data, args.model, args.imgsz, args.epochs, args.batch, args.name, args.seed
        )
        print(out)
        return 0
    if args.cmd == "track":
        from streetball.mot import read_mot, write_mot
        from streetball.track_eval import dets_from_mot_rows
        from streetball.tracker import (
            BallKalmanConfig,
            BallKalmanTracker,
            ByteTrackConfig,
            ByteTracker,
        )
        from streetball.tracking import run_tracker

        cfg = ByteTrackConfig(
            high_thresh=args.high_thresh,
            low_thresh=args.low_thresh,
            new_track_thresh=args.new_track_thresh,
            track_buffer=args.track_buffer,
            frame_rate=args.frame_rate,
        )
        frames = dets_from_mot_rows(read_mot(args.dets))
        track_rows, track_fps = run_tracker(ByteTracker(cfg), frames)
        write_mot(args.out, track_rows)
        summary: dict[str, object] = {
            "frames": len(frames),
            "n_tracks": len({r.track_id for r in track_rows}),
            "fps": track_fps,
            "out": str(args.out),
        }
        if args.ball_dets is not None:
            ball_frames = dets_from_mot_rows(read_mot(args.ball_dets))
            ball_rows, ball_fps = run_tracker(
                BallKalmanTracker(BallKalmanConfig(max_gap=args.max_gap)), ball_frames
            )
            write_mot(args.ball_out, ball_rows)
            summary["ball"] = {
                "frames": len(ball_frames),
                "rows": len(ball_rows),
                "fps": ball_fps,
                "out": str(args.ball_out),
            }
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == "track-eval":
        from streetball.mot import read_mot
        from streetball.track_eval import eval_tracks

        result = eval_tracks(read_mot(args.gt), read_mot(args.pred), args.fps, args.label)
        print(json.dumps(result, indent=2))
        return 0
    if args.cmd == "events":
        from collections import Counter

        from streetball.events import (
            EventConfig,
            box_score,
            detect_events,
            write_box_score_csv,
            write_events_jsonl,
        )
        from streetball.mot import read_mot

        try:
            x1, y1, x2, y2 = (float(v) for v in args.hoop.split(","))
        except ValueError:
            parser.error("--hoop must be 4 comma-separated numbers: x1,y1,x2,y2")
        events = detect_events(
            read_mot(args.players),
            read_mot(args.ball),
            (x1, y1, x2, y2),
            EventConfig(fps=args.fps),
        )
        write_events_jsonl(args.out / "events.jsonl", events)
        score = box_score(events)
        write_box_score_csv(args.out / "box_score.csv", score)
        print(json.dumps({"events": len(events), **Counter(e.type for e in events)}))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
