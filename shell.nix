{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  name = "varkt-gravity-assist";

  packages = with pkgs; [
    (python3.withPackages (ps: with ps; [
      numpy
      matplotlib
      typst
      pymupdf
    ]))
    typst
    ffmpeg
    stix-two
  ];

  shellHook = ''
    export MPLBACKEND=Agg
    # Кодировщик для видео: системный ffmpeg (пакет imageio-ffmpeg не нужен)
    export PATH="$PATH:${pkgs.ffmpeg}/bin"
    echo "Окружение VARKT готово."
    echo "  python3 src/main.py report           # расчёт, рисунки 1–8, сводки"
    echo "  python3 src/main.py video            # видео out/mission.mp4"
    echo "  python3 src/main.py all              # сводки и видео подряд"
    echo "  cd report && python3 build.py        # отчёт report/report.pdf"
    echo "  python3 tools/frames.py              # кадры ролика для слайдов"
  '';
}
