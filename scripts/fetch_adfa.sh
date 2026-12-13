#!/usr/bin/env bash
# Download the labelled ADFA-LD mirror into data/ (not committed).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
url=https://github.com/verazuo/a-labelled-version-of-the-ADFA-LD-dataset/raw/master/ADFA-LD.zip
curl -fL -o data/ADFA-LD.zip "$url"
echo "saved data/ADFA-LD.zip ($(du -h data/ADFA-LD.zip | cut -f1))"
