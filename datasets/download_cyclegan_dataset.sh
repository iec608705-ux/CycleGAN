#!/bin/bash

FILE=$1
URL="http://efrosgans.eecs.berkeley.edu/cyclegan/datasets/$FILE.zip"

echo "Downloading $FILE..."

wget $URL -O $FILE.zip

echo "Extracting..."
unzip $FILE.zip

echo "Done."