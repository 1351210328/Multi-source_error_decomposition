# Hybrid calibration of industrial robot considering payload variation - Datasets



## Description

The dataset contains the measurement of the position (mm) of the end-effector of an industrial robot (KUKA KR300) associated with the joint position (rad) of the robot and its payload (kg), in two different subworkspaces. For each subworkspace, 3 different payloads have been used, and for each payload, 1100 data have been measured. Thus, for each subworkspace, there is 3300 data. End-effector's dimensions are specified in the python code, in millimeters. The dataset contains also the measurement of the position (mm) of the end-effector of a collaborative robot (KUKA iiwa 14R820) associated with the joint position (rad) of the robot, in two different subworkspaces. These data have been used to train an ANN for positionning error prediction.

## Contact


Maxime Selingue, Adel Olabi, Stéphane Thiery, Richard Béarée
Laboratoire d'Ingénierie des Systèmes Physiques Et Numériques, Arts et Métiers ParisTech, Lille, France
Ecole Nationale supérieure des Arts et Métiers
8 Boulevard Louis XIV
59800 LILLE
FRANCE
emails : selinguemaxime@gmail.com ; adel.olabi@ensam.eu ; stephane.thiery@ensam.eu ; richard.bearee@ensam.eu

## RELEVANT INFORMATION

These datasets were used for our paper "Hybrid calibration of industrial robot
considering payload variation", submitted to the Journal of Intelligent and Robotics Systems. 
Each file corresponds to a specific sub-workspace, in which 1100 points were measured for 3 different masses. 
The read_datasets.py file contains a small code snippet to load the files in a Pandas dataframe. 
Tool's dimensions are (164.391, -43.986, 48.695) mm. Measurement have been made using a laser tracker API 3.
