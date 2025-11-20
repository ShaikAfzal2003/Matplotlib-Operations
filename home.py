import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

st.set_page_config(page_title="Matplotlib  Demo", layout="wide")

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("medicine_dataset.csv")
        df["Strength_mg"] = df["Strength"].astype(str).str.extract(r"(\d+)").astype(float)
        df["Index"] = np.arange(len(df))
        return df
    except:
        return None

df = load_data()

np.random.seed(42)
x = np.linspace(0, 10, 50)
y = np.sin(x)
y2 = np.cos(x)
data = np.random.normal(50, 15, 200)
errors = np.random.uniform(0.5, 2.0, size=len(x))

def show_fig(fig):
    st.pyplot(fig)

st.title("Matplotlib Operations")

st.header("1. Basic Matplotlib Operations")

st.subheader("1.1 Basic Line Plot")
fig, ax = plt.subplots()
ax.plot(x, y)
ax.set_title("Basic Line Plot")
show_fig(fig)

st.subheader("1.2 Styled Line Plot")
fig, ax = plt.subplots()
ax.plot(x, y, color="red", linestyle="--", linewidth=2, marker="o")
ax.set_title("Styled Line Plot")
ax.set_xlabel("X")
ax.set_ylabel("sin(x)")
show_fig(fig)

st.subheader("1.3 Labels, Title & Grid")
fig, ax = plt.subplots()
ax.plot(x, y)
ax.set_xlabel("X-Axis")
ax.set_ylabel("Y-Axis")
ax.set_title("Labels and Grid")
ax.grid(True)
show_fig(fig)

st.subheader("1.4 Scatter Plot")
fig, ax = plt.subplots()
ax.scatter(x, y)
ax.set_title("Scatter Plot")
ax.set_xlabel("X")
ax.set_ylabel("sin(x)")
show_fig(fig)

st.subheader("1.5 Histogram")
fig, ax = plt.subplots()
ax.hist(data, bins=15, edgecolor="black")
ax.set_title("Histogram")
ax.set_xlabel("Value")
ax.set_ylabel("Frequency")
show_fig(fig)

st.subheader("1.6 Box Plot")
fig, ax = plt.subplots()
ax.boxplot(data)
ax.set_title("Box Plot")
ax.set_ylabel("Value")
show_fig(fig)

st.subheader("1.7 Area Plot")
fig, ax = plt.subplots()
ax.plot(x, y)
ax.fill_between(x, y, alpha=0.3)
ax.set_title("Area Plot")
show_fig(fig)

st.header("2. Advanced Matplotlib Operations")

st.subheader("2.1 Multiple Lines with Legend")
fig, ax = plt.subplots()
ax.plot(x, y, label="sin(x)")
ax.plot(x, y2, label="cos(x)")
ax.set_title("Multiple Lines")
ax.legend()
show_fig(fig)

st.subheader("2.2 Axis Limits")
fig, ax = plt.subplots()
ax.plot(x, y)
ax.set_xlim(2, 8)
ax.set_ylim(-0.5, 1.0)
ax.set_title("Axis Limits")
show_fig(fig)

st.subheader("2.3 Stem Plot")
fig, ax = plt.subplots()
ax.stem(x[::4], y[::4])
ax.set_title("Stem Plot")
show_fig(fig)

st.subheader("2.4 Error Bar Plot")
fig, ax = plt.subplots()
ax.errorbar(x[::4], y[::4], yerr=errors[::4], fmt="o-", capsize=4)
ax.set_title("Error Bar Plot")
show_fig(fig)

st.subheader("2.5 Subplots (2x2 Grid)")
fig, axs = plt.subplots(2, 2, figsize=(8, 6))
axs[0, 0].plot(x, y)
axs[0, 0].set_title("Line Plot")
axs[0, 1].scatter(x, y)
axs[0, 1].set_title("Scatter")
axs[1, 0].hist(data)
axs[1, 0].set_title("Histogram")
axs[1, 1].boxplot(data)
axs[1, 1].set_title("Box Plot")
fig.suptitle("Subplots Example")
show_fig(fig)

st.subheader("2.6 Log Scale Plot")
xp = np.linspace(1, 10, 10)
yp = np.exp(xp / 3)
fig, ax = plt.subplots()
ax.plot(xp, yp)
ax.set_yscale("log")
ax.set_title("Log Scale Plot")
show_fig(fig)

st.subheader("2.7 Text & Annotation")
fig, ax = plt.subplots()
ax.plot(x, y)
ax.text(2, 0.8, "Hello")
ax.annotate("Peak", xy=(np.pi/2, 1), xytext=(2, 1.2), arrowprops={"arrowstyle": "->"})
ax.set_title("Text & Annotation")
show_fig(fig)

st.subheader("2.8 Tight Layout Demo")
fig, axs = plt.subplots(2, 2)
axs[0, 0].plot(x, y)
axs[0, 1].plot(x, y2)
axs[1, 0].hist(data)
axs[1, 1].boxplot(data)
plt.tight_layout()
show_fig(fig)

st.header("3. Medicine CSV Visualizations")

if df is None:
    st.error("medicine_dataset.csv not found in this folder.")
else:
    st.subheader("3.1 Dataset Preview")
    st.dataframe(df.head())

    st.subheader("3.2 Category-wise Count (Bar Chart)")
    cat_counts = df["Category"].value_counts()
    fig, ax = plt.subplots()
    ax.bar(cat_counts.index, cat_counts.values)
    ax.set_title("Medicines per Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45)
    show_fig(fig)

    st.subheader("3.3 Classification Split (Pie Chart)")
    class_counts = df["Classification"].value_counts()
    fig, ax = plt.subplots()
    ax.pie(class_counts.values, labels=class_counts.index, autopct="%1.1f%%")
    ax.set_title("Classification Split")
    show_fig(fig)

    st.subheader("3.4 Strength Distribution (Histogram)")
    fig, ax = plt.subplots()
    ax.hist(df["Strength_mg"].dropna(), bins=10, edgecolor="black")
    ax.set_title("Strength (mg) Histogram")
    ax.set_xlabel("Strength (mg)")
    ax.set_ylabel("Frequency")
    show_fig(fig)

    st.subheader("3.5 Top Manufacturers (Horizontal Bar Chart)")
    mfg_counts = df["Manufacturer"].value_counts().head(10)
    fig, ax = plt.subplots()
    ax.barh(mfg_counts.index, mfg_counts.values)
    ax.set_title("Top 10 Manufacturers by Count")
    ax.set_xlabel("Count")
    ax.set_ylabel("Manufacturer")
    plt.tight_layout()
    show_fig(fig)

    st.subheader("3.6 Strength vs Index (Scatter Plot)")
    fig, ax = plt.subplots()
    ax.scatter(df["Index"], df["Strength_mg"])
    ax.set_title("Strength vs Index")
    ax.set_xlabel("Index")
    ax.set_ylabel("Strength (mg)")
    show_fig(fig)
