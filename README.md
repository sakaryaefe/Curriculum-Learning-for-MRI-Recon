# Curriculum-Learning-in-Implicit-Neural-Representation-INR-for-Non-Cartesian-Dynamic-MRI

## This repository will be updated! ##
This is my SURF project that I have been working since the start of the summer of 2026 at Stanford University in the Vasanawala Group under Drs. Ali Bin Syed and Terrence Jao. 

These are some of the code snippets and files that I wrote to optimize the current baseline INR model that the lab was already using prior to me. My biggest focus was integrating the curriculum learning method into MRI recon using deep learning. By doing so, I could make use the unique advantages of different loss functions. The work has been submitted to ISMRM for evaluation. 

The four stages for curriculum learning are particularly using Huber + L2 + L1 + Charbonnier with minimal perpendicular loss function added to every stage to make sure the fine details do not disappear in any stage of the reconstruction. 
