#!/usr/bin/env bash

cp original_results/Analysis* .

find . -maxdepth 1 -name "Analysis*.py" | while read line; do
    echo "$line" >> result_analysis.txt
    python3 "$line" >> result_analysis.txt
done

# Smart FLEAT analysis
echo "" >> result_analysis.txt
echo "=== Smart FLEAT Analysis ===" >> result_analysis.txt
python3 "smart_fleat_results/Analysis of smart_fleat.py" >> result_analysis.txt 2>&1

echo "Please check file result_analysis.txt for the textual results and the pdf files for the figures."
echo "Smart FLEAT plots are saved in smart_fleat_results/"
