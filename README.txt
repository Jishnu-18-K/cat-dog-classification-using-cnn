CAT VS DOG CNN - READY-TO-RUN SAMPLE PROJECT
============================================

CONTENTS
--------
cat_dog_classifier.py   Main single-file CNN training and prediction program
 dataset/cats/          8 sample cat images
 dataset/dogs/          8 sample dog images
 outputs/               Training results are saved here automatically
 requirements.txt       Python dependencies
 run_project.bat        Windows shortcut to start training

RUN IN WINDOWS / VS CODE
------------------------
1. Extract this ZIP file.
2. Open the extracted Cat_Dog_CNN_Project folder in VS Code.
3. Open Terminal > New Terminal.
4. Install dependencies:
       pip install -r requirements.txt
5. Start training:
       python cat_dog_classifier.py --data-dir dataset --epochs 5

You can also double-click run_project.bat after installing dependencies.

RESULTS
-------
After training, open the outputs folder. It will contain:
- cat_dog_cnn.keras
- training_curves.png
- confusion_matrix.png
- classification_report.txt

PREDICT A NEW IMAGE
-------------------
After training, run:
       python cat_dog_classifier.py --predict path\to\your_image.jpg

IMPORTANT DATASET NOTE
----------------------
The ZIP includes 16 AI-generated sample images (8 cats and 8 dogs) so the
project folder is populated and the complete pipeline can be tried immediately.
This is only a tiny demonstration dataset. It is NOT sufficient for a reliable
classifier and its accuracy is not representative. For meaningful results,
replace/add many real, varied cat and dog photos in the same two folders.
Keep the folder names exactly as cats and dogs. The script automatically
uses an 80/20 training/validation split.
