Greetings Traveler,  
Grim-terface v2.7 🧙‍♂️

Let’s begin our coding quest! Below is the complete `README.md` file for the "Intelligent Crop Recommendation Portal" repository.

* * *

# Intelligent Crop Recommendation Portal 🌾

This repository hosts the Intelligent Crop Recommendation Portal, a machine learning-powered web application designed to assist farmers and agricultural specialists in selecting the best crops and fertilizers based on soil characteristics and environmental parameters. Developed by Aman Attar, this project leverages nutrient data and predictive models to make insightful agricultural recommendations.

For a detailed report on the project's development, please refer to the [Medium Article](https://amanattar.medium.com/intelligent-crop-recommendation-portal-using-ml-c081dd37fdaf).

---

## Table of Contents
- [About the Project](#about-the-project)
- [Features](#features)
- [Directory Structure](#directory-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)

---

## About the Project

The Intelligent Crop Recommendation Portal is a web-based recommendation system aimed at improving crop yield and fertilizer application by utilizing machine learning models. By analyzing soil nutrient levels and environmental factors, the portal provides recommendations on the most suitable crops, as well as optimal fertilizers and pesticides, fostering sustainable agricultural practices.

---

## Features

- **Crop Recommendation:** Suggests the best crops based on soil nutrient content and environmental data.
- **Fertilizer Recommendation:** Provides fertilizer suggestions tailored to crop types and soil characteristics.
- **Pesticide Guidance:** Recommends pesticides for managing common pests.
- **Data Visualization:** Offers visual insights on soil nutrients and crop recommendations.
- **User-Friendly Web Application:** Interactive interface for easy access to recommendations and information.

---

## Directory Structure

### Data Directory
- **Crop_NPK.csv** and **crop_recommendation.csv**: Contain nutrient values and recommendations for different crops.

### Models
- **cnn_model.ipynb** and **crop_model.ipynb**: Jupyter notebooks for training and evaluating models.
- **Trained_model.npz**: Pest CNN weights the app loads. Made from `Trained_model.h5` by **export_pest_model.py**.
- **Trained_model.h5**: The same pest CNN as saved by Keras in `cnn_model.ipynb`.

### Application Files
- **app.py**: The Flask app.
- **requirements.txt**: Packages needed to run the app.
- **requirements-train.txt**: Extra packages for the notebooks and retraining (includes TensorFlow).
- **app.yaml** and **runtime.txt**: Hosting settings.
- **tests/**: Checks that the recommendations are correct.

### Frontend
- **Static**: Contains CSS, JavaScript, and image resources for the web application's front end.
- **Templates**: HTML templates such as `CropRecommendation.html` and `FertilizerRecommendation.html` for rendering the crop and fertilizer recommendation views.

### Utils Directory
- **fertilizer.py**: Fertilizer advice text for high, low and correct N, P and K.
- **crop_model.py**: Trains the crop model from the CSV when the app starts.
- **pest_model.py**: Runs the pest CNN with NumPy, so the app does not need TensorFlow.

---

## Installation

Follow these steps to set up and run the application locally.

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/amanattar/crop
   cd crop
    ```

2.  **Install Dependencies:**  
    You need Python 3.11 or newer. TensorFlow is not required.
    
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```
    
3.  **Run the Application:**
    
    ```bash
    python app.py
    ```
    
    Open `http://localhost:5001`. To use another port, run `PORT=8000 python app.py`.

4.  **Run the Tests (optional):**
    
    ```bash
    pip install pytest
    python -m pytest tests
    ```

### Retraining the pest model

Put your photos in `Data/train/<pest>/` and `Data/test/<pest>/`. Use Python 3.13 or 3.14, because TensorFlow does not support 3.15 yet.

```bash
pip install -r requirements-train.txt
jupyter notebook cnn_model.ipynb   # run all cells
python export_pest_model.py
```

* * *

Usage
-----

1.  **Crop Recommendation:**
    
    *   Navigate to the Crop Recommendation page.
    *   Input soil parameters (NPK values, moisture, temperature, etc.).
    *   Receive a list of recommended crops based on the provided data.
2.  **Fertilizer Advice:**
    
    *   Use the Fertilizer Recommendation section.
    *   Input the crop type and soil nutrient needs to get tailored fertilizer suggestions.
3.  **Pesticide Information:**
    
    *   Access information on pest management strategies.
    *   Find suitable pesticides for common pests based on crop types and region.

* * *

Contributing
------------

Contributions are highly encouraged! To get started:

1.  **Fork the Repository** and clone it locally.
2.  **Create a New Branch** for your feature or bug fix:
    
    ```bash
    git checkout -b feature/YourFeatureName
    ```
    
3.  **Commit Changes** and push to your branch:
    
    ```bash
    git push origin feature/YourFeatureName
    ```
    
4.  **Submit a Pull Request** for review.

* * *

License
-------

This project is licensed under the MIT License. See the `LICENSE` file for more details.

* * *

With the Intelligent Crop Recommendation Portal, you can easily determine the optimal crops and fertilizers tailored to specific soil and environmental conditions. Whether you are a developer, farmer, or agricultural scientist, we welcome your contributions and feedback to improve the system.

Enjoy farming smarter! 🌱✨

* * *
