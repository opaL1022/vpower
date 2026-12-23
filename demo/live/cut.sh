#!/bin/bash
# cut.sh [dir]: cut the recording <dir>/live4.mp4 into speed-varied segments (×8, 1×, ×16, freezes with boxes) -> <dir>/live4_cut.mp4
# The times are seconds into the recording of job 1105658; the labels in seg/{x8,x16,x1,fz}.txt are made by hand.
D=${1:-.}; cd "$D"; F=/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc
lab() { echo "drawtext=fontfile=${F}:textfile=seg/$1.txt:fontsize=40:fontcolor=0xE5C07B:x=w-tw-70:y=24"; }
box="drawbox=x=86:y=811:w=490:h=44:color=0xE5C07B@0.9:t=4,drawbox=x=959:y=811:w=490:h=44:color=0xE5C07B@0.9:t=4"
enc=(-an -c:v libx264 -crf 18 -pix_fmt yuv420p -r 30)
sp() { ffmpeg -v error -y -ss $1 -to $2 -i live4.mp4 -vf "setpts=(PTS-STARTPTS)/$3,fps=30,$(lab $4)" "${enc[@]}" seg/$5.mp4; }
fz() { ffmpeg -v error -y -ss $1 -i live4.mp4 -frames:v 1 seg/$3.png && ffmpeg -v error -y -loop 1 -t $2 -i seg/$3.png -vf "fps=30,$box,$(lab fz),format=yuv420p" "${enc[@]}" seg/$3.mp4; }
sp 336 364 8 x8 A; sp 364 373 1 x1 B; sp 373 491 16 x16 C; fz 491.5 4 D; sp 515 524 1 x1 E; sp 524 618 16 x16 F; fz 618.5 4.5 G
for s in A B C D E F G; do echo "file '$D/seg/$s.mp4'"; done > seg/list.txt
ffmpeg -v error -y -f concat -safe 0 -i seg/list.txt -c copy live4_cut.mp4
for s in A B C D E F G; do printf "%s %s\n" $s $(ffprobe -v error -show_entries format=duration -of csv=p=0 seg/$s.mp4); done
ffprobe -v error -show_entries format=duration -of csv=p=0 live4_cut.mp4
ffmpeg -v error -y -ss 2 -i seg/D.mp4 -frames:v 1 -vf "crop=1920:330:0:600,scale=960:-1" peek/D.png
ffmpeg -v error -y -ss 5 -i seg/E.mp4 -frames:v 1 -vf "crop=1920:330:0:60,scale=960:-1" peek/E.png
