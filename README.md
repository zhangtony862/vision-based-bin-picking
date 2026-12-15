# vision-based-bin-picking
Code and artifacts from a vison-based bin picking project I made for a class at University of Minnesota: CSCI 5551 Introduction to Intelligent Robotic Systems

This repo contains the source code for running the simulation and the real robot.
The only code I wrote is in the `bin_pick`, `bin_description`, and `bin_bringup` packages.

`bin.launch.xml` launches the simulated robot. `real.launch.xml` is for launching when connected to the real robot.

Hardware:
- A bin with camera mount (You will need to set the URDF for your specific bin)
- ASUS Xtion Pro live (feel free to fork and use a different cam)
- Kinova Gen3 Lite (optional with simulation)

It also contains the final presentation, report, and demo videos for the project.

The rest of the packages are from these two sources. They show you how to get the packages needed. You should remove the packages that initially come in this repo cause they didn't copy right through git or something i guess.
- [ros2_kortex](https://github.com/Kinovarobotics/ros2_kortex)
- [ros2_asus_xtion](https://github.com/mgonzs13/ros2_asus_xtion)

This project would not be possible without this [excellent tutorial](https://gitlab.oit.duke.edu/introtorobotics/mems-robotics-toolkit/-/blob/main/guides/kinova_gen3_lite_moveit2_guide.md?ref_type=heads)

Special thanks to my friends and family who provided love and support throughout my degrees.
