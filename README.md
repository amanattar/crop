# Intelligent Crop Recommendation Portal (AgriCare)

A Flask web app that helps farmers decide what to grow, how to correct their soil and how to deal with pests. It uses machine learning for the crop and pest tools.

- [Project report on Medium](https://amanattar.medium.com/intelligent-crop-recommendation-portal-using-ml-c081dd37fdaf)
- [Research paper in IRJMETS, June 2022 (PDF)](https://www.irjmets.com/uploadedfiles/paper/issue_6_june_2022/27077/final/fin_irjmets1656439850.pdf)

## What it does

| Tool | You enter | You get | How it works |
|---|---|---|---|
| **Crop** | N, P, K, pH, rainfall, temperature, humidity | The most suitable of 22 crops | 13 scikit-learn models vote |
| **Fertilizer** | N, P, K and the crop you want to grow | Advice for each nutrient that is too high or too low | Compares your soil with the crop's needs in `Data/Crop_NPK.csv` |
| **Pesticide** | A photo of the pest | The pest's name, with products and doses | A small convolutional neural network (CNN) |

The pest model recognises aphids, armyworm, beetle, bollworm, earthworm, grasshopper, mites, mosquito, sawfly and stem borer. Earthworms are good for soil, so the app does not suggest a pesticide for them.

## Run it on your computer

You need Python 3.11 or newer. TensorFlow is not required.

```bash
git clone https://github.com/amanattar/crop
cd crop
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://localhost:5001>. To use another port on Mac or Linux, run `PORT=8000 python app.py`.

### Try it

On the Crop page, enter these values. The answer should be **rice**.

| N | P | K | pH | Rainfall (mm) | Temperature (°C) | Humidity (%) |
|---|---|---|---|---|---|---|
| 91 | 35 | 39 | 6.9 | 206 | 23.7 | 80 |

On the Pesticide page, upload `tests/fixtures/mite.jpg`. The answer should be **mites**.

## Accuracy

| Model | Data | Accuracy |
|---|---|---|
| Crop | 2,200 rows, 100 for each of 22 crops | 98.1% on rows held out from training (average of 4 random 85/15 splits) |
| Pest | 3,001 training and 500 test photos | 95% on the test photos, as recorded in `cnn_model.ipynb` |

The pest photos are not included in this repository.

## Limitations

- **Pesticide doses are a guide only.** Rates depend on the crop and the country. Always follow the product label.
- Some of the products shown are registered in the Philippines and may not be sold in India.
- The pest model always picks one of its 10 classes, even if the photo shows something else.
- Uploaded photos are saved in `static/user uploaded`, so the app needs a host that lets it write to its own folder.

## Project structure

```
app.py                    Flask app and page routes
utils/
  crop_model.py           Trains the crop model when the app starts
  pest_model.py           Runs the pest CNN with NumPy
  fertilizer.py           Fertilizer advice text
Data/
  crop_recommendation.csv Training data for the crop model
  Crop_NPK.csv            Ideal N, P and K for 30 crops
Trained_model.npz         Pest CNN weights used by the app
Trained_model.h5          The same CNN as saved by Keras
export_pest_model.py      Converts the .h5 file to .npz
templates/, static/       Web pages, styles and images
tests/                    Checks that the recommendations are correct
Preprocessing.ipynb       Explores the crop data
crop_model.ipynb          Crop model experiments
cnn_model.ipynb           Trains the pest CNN
requirements.txt          Packages for the app
requirements-train.txt    Extra packages for the notebooks
```

## Run the tests

```bash
pip install pytest
python -m pytest tests
```

## Retrain the models

**Crop model:** edit `Data/crop_recommendation.csv` and restart the app. A new crop also needs a photo at `static/img/crop/<crop>.jpg`.

**Pest model:** put photos in `Data/train/<pest>/` and `Data/test/<pest>/`, one folder for each of the 10 pests. Use Python 3.13 or 3.14, because TensorFlow does not support 3.15 yet.

```bash
pip install -r requirements-train.txt
jupyter notebook cnn_model.ipynb   # run all cells
python export_pest_model.py
```

## Contributing

Fork the repository, make your change on a new branch, run the tests and open a pull request.

## License

[MIT](LICENSE)

Created by [Aman Attar](https://github.com/amanattar).
