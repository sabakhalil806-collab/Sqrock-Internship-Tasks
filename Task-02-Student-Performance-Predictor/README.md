<div align="center">

<img src="screenshots/banner.svg" alt="Student Performance Predictor" width="100%">

<br>

![Python](https://img.shields.io/badge/Python-3.11-344638?style=for-the-badge&logo=python&logoColor=white&labelColor=849B7B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-344638?style=for-the-badge&logo=scikitlearn&logoColor=white&labelColor=849B7B)
![Streamlit](https://img.shields.io/badge/Streamlit-App-344638?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=849B7B)
![Pandas](https://img.shields.io/badge/Pandas-Data-344638?style=for-the-badge&logo=pandas&logoColor=white&labelColor=849B7B)

**🎓 Predict a student's final marks and flag who may need extra support 🌱**

[✨ Features](#-features) •
[📊 Dataset](#-dataset) •
[🏆 Results](#-results) •
[🚀 Quick Start](#-quick-start) •
[👩‍💻 Author](#-author)

</div>

---

## 📸 App Preview

<div align="center">
  <img src="screenshots/app.png" alt="Student Performance Predictor app" width="80%">
  <p><em>Enter a student's details and get predicted marks, a status, and suggestions.</em></p>
</div>

---

## 💡 About the Project

Schools and colleges want to **identify struggling students early**. This project
trains regression models on academic and personal factors to predict a student's
**final marks**, then serves the best model in a clean, easy-to-use web app.

---

## ✨ Features

| | Feature | Details |
|---|---|---|
| 🧹 | **Data preprocessing** | Missing values, encoding, scaling, train/test split |
| 🔍 | **Exploratory analysis** | Histograms, scatter plots, correlation heatmap |
| 🤖 | **Three models** | Linear Regression, Decision Tree, Random Forest |
| 🛡️ | **Generalization checks** | Cross-validation, tuning, train/test gap, learning curve |
| 📏 | **Evaluation metrics** | MAE, MSE and R² score |
| 🌿 | **Streamlit app** | Predicted marks, status badge, tips and model stats |

---

## 📊 Dataset

A synthetic dataset of 1,000 students (or plug in any Kaggle CSV).

| 🏷️ Column | 📝 Description |
|---|---|
| 📚 Study Hours | Daily study hours |
| 🗓️ Attendance | Attendance percentage |
| 📝 Previous Score | Previous exam score (0-100) |
| ✏️ Assignments Score | Assignment score (0-100) |
| 🚻 Gender | Male / Female |
| 👨‍👩‍👧 Parent Education | High School / Bachelor / Master |
| 🎯 **Final Marks** | **Target variable (0-100)** |

---

## 🏆 Results

Evaluated on unseen test data:

| 🤖 Model | MAE ⬇️ | MSE ⬇️ | R² ⬆️ |
|---|---|---|---|
| Linear Regression | 3.53 | 20.01 | 0.788 |
| Decision Tree | 5.00 | 39.00 | 0.588 |
| 🌲 **Random Forest (tuned)** | 3.92 | 24.16 | 0.745 |

> 🌱 Results use synthetic data and will differ on a real dataset. The tuned
> Random Forest has a small train/test gap, so it generalizes well.

**Prediction levels in the app**

| Predicted marks | Status |
|---|---|
| Below 50 | ⚠️ Needs Support |
| 50 to 69 | 🙂 Average |
| 70 and above | 🌟 Good |

---

## 🗂️ Project Structure

```
Task-02-Student-Performance-Predictor/
├── 🖥️  app.py                           # Streamlit web app
├── 🧠  train_model.py                   # Tunes, evaluates and saves the model
├── 📈  student_performance_predictor.py # Data creation, EDA, model comparison
├── 📦  requirements.txt                 # Dependencies
├── 🎨  .streamlit/config.toml           # App theme colors
├── 🖼️  screenshots/                     # Banner and app images
└── 📖  README.md
```

---

## 🚀 Quick Start

```bash
# 1️⃣ Install dependencies
pip install -r requirements.txt

# 2️⃣ Train and save the model (creates student_model.joblib)
python train_model.py

# 3️⃣ Launch the app
streamlit run app.py
```

Want the full EDA charts and model comparison?

```bash
python student_performance_predictor.py
```

---

## 🎨 Design Palette

| Color | Hex | Used for |
|---|---|---|
| 🟨 Warm Cream | `#FAF8F1` | Main background |
| 🟩 Light Sage | `#E8EFE5` | Section backgrounds |
| ⬜ Pure White | `#FFFFFF` | Cards and forms |
| 🌿 Soft Sage | `#B8C9B0` | Borders and accents |
| 🍃 Sage Green | `#849B7B` | Decorative accents |
| 🌲 Forest Green | `#344638` | Headings, text, buttons |

---

## 👩‍💻 Author

<div align="center">

**Saba Khalil**

[![GitHub](https://img.shields.io/badge/GitHub-sabakhalil806--collab-344638?style=for-the-badge&logo=github&logoColor=white&labelColor=849B7B)](https://github.com/sabakhalil806-collab)

⭐ If you like this project, give it a star! ⭐

</div>
