import argparse


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", default="quick", choices=["quick", "full"])
    parser.add_argument(
        "--model",
        default="rf",
        choices=["rf", "svm", "lr", "mlp", "cnn1d", "cnn2d", "autogluon"],
    )

    args = parser.parse_args()

    limit = 300 if args.mode == "quick" else None
    print(f"Running {args.model} model in {args.mode} mode")

    # Import only the selected model (prevents dependency crashes)
    if args.model == "mlp":
        from src.train_mlp import train as train_mlp
        train_mlp(limit=limit)

    elif args.model == "cnn1d":
        from src.train_cnn1d import train as train_cnn1d
        train_cnn1d(limit=limit)

    elif args.model == "cnn2d":
        from src.train_cnn2d import train as train_cnn2d
        train_cnn2d(limit=limit)

    elif args.model == "autogluon":
        from src.train_autogluon import train as train_autogluon
        train_autogluon(limit=limit)

    else:
        from src.train_classical import train
        train(limit=limit, model_name=args.model)


if __name__ == "__main__":
    main()
