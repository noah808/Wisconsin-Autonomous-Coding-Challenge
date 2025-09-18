import csv
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from ultralytics import YOLO

mpl.rcParams['animation.ffmpeg_path'] = '/opt/homebrew/bin/ffmpeg'

x = []
y = []
z = []

gc_x = []
gc_y = []
gc_z = []

countLostFrames = [] # tracks lost frames for smoothing in end (traffic light)

with open("bbox_light.csv", "r") as f:
    model = YOLO("yolov8s.pt")
    reader = csv.reader(f)
    next(reader) # skip header
    for row in reader:
        # get traffic light position from csv file
        u, v = ((int(row[1]) + int(row[3]))/2, (int(row[2]) + int(row[4]))/2) # get center point (u,v)
        frame = row[0]
        while len(frame) < 6:
            frame = "0" + frame # add leading zeros for file name
        xyz = np.load("xyz/depth"+frame+".npz")
        xyz = xyz[xyz.files[0]]
        X, Y, Z = xyz[int(v), int(u), :3]
        X = float(X)
        Y = float(Y)
        Z = float(Z)
        if np.isnan(X) or np.isnan(Y) or np.isnan(Z): # ignore nan values
            countLostFrames.append(int(frame))
            continue
        x.append(X)
        y.append(Y)
        z.append(Z)
        # get golf cart position from yolo model
        results = model.predict(source = "rgb/left"+frame+".png", conf = 0.4, verbose = False)
        found = False
        for bounding_box, class_id in zip(results[0].boxes, results[0].boxes.cls):
            class_name = results[0].names[int(class_id)]
            if class_name == "truck": # golf cart is classified as truck by yolo model
                x1, x2, y1, y2 = map(int, bounding_box.xyxy[0].tolist())
                u, v = (x1 + x2) // 2, (y1 + y2) // 2
                GC_X, GC_Y, GC_Z = xyz[int(v), int(u), :3]
                GC_X = float(GC_X)
                GC_Y = float(GC_Y)
                GC_Z = float(GC_Z)
                found = True
                gc_x.append(GC_X)
                gc_y.append(GC_Y)
                gc_z.append(GC_Z)
                break
        if not found:
            gc_x.append(np.nan)
            gc_y.append(np.nan)
            gc_z.append(np.nan)

for i in countLostFrames: # smooth out lost frames by averaging previous frame and next frame (traffic light)
    x1 = x[i-1]
    x2 = x[i]
    y1 = y[i-1]
    y2 = y[i]
    z1 = z[i-1]
    z2 = z[i]
    # average frame and next frame for each coordinate
    x.insert(i, (x1 + x2) / 2)
    y.insert(i, (y1 + y2) / 2)
    z.insert(i, (z1 + z2) / 2)

for i in range(len(gc_x)): # smooth out lost frames by averaging previous frame and next frame (golf cart)
    if np.isnan(gc_x[i]):
        prev = i-1
        while prev >= 0 and np.isnan(gc_x[prev]):
            prev -= 1
        next = i+1
        while next < len(gc_x) and np.isnan(gc_x[next]):
            next += 1
        if prev >= 0 and next < len(gc_x):
            gc_x[i] = (gc_x[prev] + gc_x[next]) / 2
            gc_y[i] = (gc_y[prev] + gc_y[next]) / 2
        elif prev >= 0:
            gc_x[i] = gc_x[prev]
            gc_y[i] = gc_y[prev]
        elif next < len(gc_x):
            gc_x[i] = gc_x[next]
            gc_y[i] = gc_y[next]

# change golf cart coordinates to light-relative
gc_x = [gc_x[i] - x[i] for i in range(len(gc_x))]
gc_y = [gc_y[i] - y[i] for i in range(len(gc_y))]

# change car coordinates to light-relative, trim x,y to fit to gc_x,gc_y length
x = [-coord for coord in x]
y = [-coord for coord in y]
x = x[:295]
y = y[:295]

plt.grid(True)
# estimate best fit line
bfLine = np.polyfit(x, y, 10) # traffic light data best fit line
eq = np.poly1d(bfLine) # traffic light data equation coefficients
xRange = np.linspace(min(x), max(x), len(x))
y_smooth = eq(xRange)
plt.plot(xRange, y_smooth, color="blue", label="Car Path")
plt.xlabel("X (Forward)")
plt.ylabel("Y (Left)")
plt.axis("equal")
plt.scatter(0, 0, c="black", s=150, marker="*", label="Traffic Light")
plt.scatter(min(x), min(y), c="green", s=150, marker="x", label="Start")
plt.scatter(x[-1], y[-1], c="red", s=150, marker="o", label="End")
plt.legend()
plt.savefig("trajectory.png", dpi=300)
gc_bfLine = np.polyfit(gc_x, gc_y, 10)
gc_eq = np.poly1d(gc_bfLine)
gc_xRange = np.linspace(min(gc_x), max(gc_x), len(x))
gc_y_smooth = gc_eq(gc_xRange)
plt.plot(gc_xRange, gc_y_smooth, color="purple", label="Golf Cart Path")
plt.savefig("trajectory_v2.png") # trajectory plot with golf cart and car, light-relative
plt.show()

# prepare best fit line for golf cart path
gc_bfLine = np.polyfit(gc_x, gc_y, 10)
gc_eq = np.poly1d(gc_bfLine)
gc_xRange = np.linspace(min(gc_x), max(gc_x), len(x))
gc_y_smooth = gc_eq(gc_xRange)

# configure animation plot
fig, ax = plt.subplots(figsize=(8,8))
all_x = np.concatenate([x, gc_x])
all_y = np.concatenate([y, gc_y])

ax.set_xlim(min(all_x) - 1, max(all_x) + 1)
ax.set_ylim(min(all_y) - 1, max(all_x) + 1)
ax.set_aspect('equal', adjustable='box')

ax.set_xlabel("X (Forward)")
ax.set_ylabel("Y (Left)")
ax.set_title("Bird's-Eye View Trajectory")
ax.grid(True)

# Plot traffic light at origin
ax.scatter(0, 0, c="black", s=150, marker="*", label="Traffic Light")

# Lines for car and golf cart
car_line, = ax.plot([], [], color="blue", lw=2, label="Car Path")
gc_line, = ax.plot([], [], color="green", lw=2, label="Golf Cart Path")
ax.legend()


# initialization function
def init():
    car_line.set_data([], [])
    gc_line.set_data([], [])
    return car_line, gc_line


# animation helper function
def animate(i):
    # Plot up to frame i
    car_line.set_data(xRange[:i], y_smooth[:i])
    gc_line.set_data(gc_xRange[:i], gc_y_smooth[:i])
    return car_line, gc_line


frameCount = 295 # set frames value for animation
# call matplotlib animation function with plot, animate helper function, initialization function, and frameCount
ani = animation.FuncAnimation(
    fig, animate, init_func=init, frames=frameCount, interval=50, blit=True
)
ani.save("trajectory.mp4", writer="ffmpeg", fps=20)