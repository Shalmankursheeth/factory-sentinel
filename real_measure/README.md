# Real-photo measurement (needs YOUR photos)

`fixture/` holds generated STAND-IN images only, to test the code. Replace them with real photos before quoting any number.

## How to shoot (30-60 min)
1. Print a chessboard: 7x5 inner corners (8x6 squares), each square exactly 10 mm. Print at 100% scale; check one square with a ruler. Stick it flat on card.
2. Plain, matte, contrasting background (white paper under dark parts, or black under light parts). Even light, no shadows or glare.
3. Camera directly overhead, phone parallel to the table, parts and board on the SAME flat surface. Fill the frame (more pixels per mm = better).
4. 30-50 parts (bolts, washers, plates, coins). Measure each with calipers; write truth.csv: file,width_mm,length_mm,hole_mm.
5. Include one part you measure very carefully as the master/gauge.

## Run
python measure_photos.py photos truth.csv --master master.jpg

## What the test on stand-in images showed
- Resolution limit: at ~4 px/mm one pixel is 0.25 mm, so width/length errors jump by about 1 px (0.23 mm) between photos. A master offset cannot remove that.
- To reach +-0.1 mm you need roughly 10 px/mm or more (move closer, higher-resolution camera, or add sub-pixel edge fitting as in ../measure/measure.py).
- Hole size (area-based) was less affected: bias 0.03 mm after the master offset.
- Assumes camera perpendicular to the table. Tilt or lens distortion adds error that this tool does not correct.
