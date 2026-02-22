#  Long-Tailed Medical Image Classification by Veena and Anubhav

This readme file provides detail on the file structure of our project.

There are 6 main file components:

1. dataset.py
2. model.py
3. training directories
4. util_functions.py
5. eval.py
6. final_report.pdf
7. _sandbox and _archive directories



## dataset.py
Contains dataset class for training data. This loads data from /cwork filesystem in Duke's cluster. If you need access let us know!

## model.py
Contains code for all of our models:

1. Base CNN
2. Assymetric Loss function Class
3. MoEx implementation on CNN and ViT
4. Manifold implementation on CNN and Vit

Note that for base ViT model, we use architecture and pretrained weights  ```from torchvision.models import vit_b_16, ViT_B_16_Weights```.

## Training directories
We have two of these:

1. train_cnn_py: Contains all the training codes and results for CNN.
2. train_vit_py: Contains all the training codes and results for ViT.

## util_functions.py
Contains code for utility functions on our project.

## eval.py
Contains code for calculating evaluation metrics: Accuracy, AUROC, AUPR and F1 on test dataset.

## final_report.pdf
This is the final report that we wrote using results.

## _sandbox and _archive directories
These are directories we use to be creative and experiment!!



