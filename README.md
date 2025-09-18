Overview:
- Goal: Plot the motion of both the car and the golf cart seen in frame relative to the traffic-light ahead.
- Approach: Use csv file data and YOLO data predicted from frames in rgb folder to get coordinates of both traffic light
and golf cart on screen. Then, use depth data to determine real 3d coordinates and plot them using matplotlib.
- Output: A static PNG plot of the trajectory of the car (trajectory.png), a static PNG plot of the trajectory of the
car and the golf cart (trajectory_v2.png), and an animated MP4 showing both trajectories over time (trajectory.mp4), all 
light-relative.

Dependencies:
- Python >= 3.10, numpy, matplotlib, ultralytics, ffmpeg
- To install, run pip install numpy matplotlib ultralytics. Ensure homebrew is installed. Then, run brew install ffmpeg.

Method:
1. Take the center of the traffic light bounding box (average x and y of the 2 corners provided) and the center of the 
golf cart bounding box (average x and y of the outputted "truck" bounding box from YOLO model).
2. Look up (u, v) in the .npz file to get real world XYZ coordinates for each.
3. Add real world coordinates for each to their respective lists (x, y, z, gc_x, gc_y, gc_z).
4. Before plotting, transform coordinates from car-relative to traffic-light relative. Additionally, create best fit lines
to populate best fit lists y_smooth and gc_y_smooth to be used in plotting.
5. Create 3 separate plots: one static plot of the best fit line for the car (using xRange, y_smooth lists), one static plot of the 
best fit lines for both the car and the golf cart (using xRange, y_smooth and gc_xRange, gc_y_smooth) lists, and one animated
plot showing the positions of both over time instead of statically.

Assumptions:
1. Each frame in bbox_light.csv corresponds to one and only one frame in the video (rgb folder).
2. CSV file follows a standard format throughout. So does NPZ file. Each PNG frame file can be read in correctly without issue.
3. The traffic-light coordinates are correct from the csv and outline a singular traffic light (there are multiple in frame).
4. The depth .npz files for each frame are accurate and accurately represent where the object on screen is in the real world.
5. NaN data can be smoothed by neighboring frames.
6. A 10th degree polynomial is decently sufficient to represent the best fit line of the data.
7. YOLO correctly classifies and creates a correct bounding box for the golf cart (data can be smoothed when YOLO does not detect the cart).

Results:

The plots show the car and golf cart trajectories relative to the traffic light. The animation demonstrates motion over time.


<img src="trajectory.png" alt="Trajectory" width="400"/><br>
<img src="trajectory_v2.png" alt="Trajectory" width="400"/><br>
<img src="trajectory.gif" alt="Animation" width="400"/>

