# PlantVillage Dataset - Tomato Subset

## Dataset Source
The dataset used in this project is a subset of the **PlantVillage** dataset, originally published by Mohanty et al. (2016). It can be downloaded from Kaggle:
[PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)

## Classes
The dataset focuses on 10 tomato leaf categories:
1. Tomato___Bacterial_spot
2. Tomato___Early_blight
3. Tomato___Late_blight
4. Tomato___Leaf_Mold
5. Tomato___Septoria_leaf_spot
6. Tomato___Spider_mites Two-spotted_spider_mite
7. Tomato___Target_Spot
8. Tomato___Tomato_Yellow_Leaf_Curl_Virus
9. Tomato___Tomato_mosaic_virus
10. Tomato___healthy

The total dataset consists of approximately 14,500 images. 

## How to Download

### Using Kaggle API
```bash
pip install kaggle
# Ensure kaggle.json is in your ~/.kaggle/ directory
kaggle datasets download -d arjuntejaswi/plant-village -p data/raw/
unzip data/raw/plant-village.zip -d data/raw/
```

### Manual Download
1. Visit [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village).
2. Download the ZIP file.
3. Extract the contents into the `data/raw/` directory.

## Directory Structure After Download
```
data/
└── raw/
    └── PlantVillage/
        ├── Tomato_Bacterial_spot/
        ├── Tomato_Early_blight/
        ├── Tomato_Late_blight/
        ├── Tomato_Leaf_Mold/
        ├── Tomato_Septoria_leaf_spot/
        ├── Tomato_Spider_mites_Two_spotted_spider_mite/
        ├── Tomato__Target_Spot/
        ├── Tomato__Tomato_YellowLeaf__Curl_Virus/
        ├── Tomato__Tomato_mosaic_virus/
        └── Tomato_healthy/
```

## Citation
Mohanty SP, Hughes DP, Salathé M (2016) Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science 7:1419. doi: 10.3389/fpls.2016.01419
