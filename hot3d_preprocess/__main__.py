from .cli import main

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("중단했습니다. 같은 명령을 다시 실행하면 완료된 클립을 건너뜁니다.")
