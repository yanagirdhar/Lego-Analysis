from flask import Flask, render_template
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

@app.route("/")
def index():

    # LOAD DATA
    colors_df = pd.read_csv("data/colors.csv")
    themes_df = pd.read_csv("data/themes.csv")
    sets_df = pd.read_csv("data/sets.csv")

    # DATASET SUMMARY
    total_sets = len(sets_df)
    total_themes = themes_df["id"].nunique()
    total_colours = colors_df["name"].nunique()

    average_parts = round(sets_df["num_parts"].mean(), 2)

    largest_set = sets_df.loc[sets_df["num_parts"].idxmax()]

    first_year_sets = sets_df.query("year == 1949")

    top5_largest = (
        sets_df.sort_values("num_parts", ascending=False)
        .head(5)
        [["set_num", "name", "year", "num_parts"]]
        .values.tolist()
    )

    # ANALYSIS 1: TRANSPARENT VS OPAQUE COLOURS
    colour_counts = colors_df["is_trans"].value_counts()

    opaque = int(colour_counts[False])
    transparent = int(colour_counts[True])

    plt.figure(figsize=(6,4))

    plt.bar(
        ["Opaque", "Transparent"],
        [opaque, transparent]
    )

    plt.title("Transparent vs Opaque LEGO Colours")
    plt.ylabel("Number of Colours")

    plt.tight_layout()
    plt.savefig("static/colours_bar.png")
    plt.close()

    # ANALYSIS 2: SETS RELEASED PER YEAR
    sets_by_year = (
        sets_df.groupby("year")["set_num"]
        .count()
    )

    plt.figure(figsize=(10, 5))
    plt.plot(sets_by_year[:-1].index,
             sets_by_year[:-1].values)

    plt.title("Number of LEGO Sets Released per Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Sets")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("static/sets_per_year.png")
    plt.close()

    # ANALYSIS 3: THEMES RELEASED PER YEAR
    themes_by_year = (
        sets_df.groupby("year")
        .agg({"theme_id": pd.Series.nunique})
    )

    themes_by_year.rename(
        columns={"theme_id": "nr_themes"},
        inplace=True
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        themes_by_year.index[:-1],
        themes_by_year.nr_themes[:-1]
    )

    plt.title("Number of LEGO Themes Released per Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Themes")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("static/themes_per_year.png")
    plt.close()

    # ANALYSIS 4: SETS vs THEMES
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax2 = ax1.twinx()

    ax1.plot(
        sets_by_year.index[:-1],
        sets_by_year[:-1],
        color="green"
    )

    ax2.plot(
        themes_by_year.index[:-1],
        themes_by_year.nr_themes[:-1],
        color="blue"
    )

    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of Sets", color="green")
    ax2.set_ylabel("Number of Themes", color="blue")

    plt.title("LEGO Sets vs Themes Over Time")

    plt.tight_layout()
    plt.savefig("static/sets_vs_themes.png")
    plt.close()

    # ANALYSIS 5: AVERAGE PARTS PER SET
    parts_per_set = (
        sets_df.groupby("year")
        .agg({"num_parts": "mean"})
    )

    parts_per_set.rename(
        columns={"num_parts": "average_num_parts"},
        inplace=True
    )

    plt.figure(figsize=(10, 5))

    plt.scatter(
        parts_per_set[:-1].index,
        parts_per_set[:-1]["average_num_parts"]
    )

    plt.title("Average Number of Parts per LEGO Set")
    plt.xlabel("Year")
    plt.ylabel("Average Number of Parts")

    plt.tight_layout()
    plt.savefig("static/scatter_parts.png")
    plt.close()

    # ANALYSIS 6: TOP LEGO THEMES
    set_theme_count = sets_df["theme_id"].value_counts()

    set_theme_count = pd.DataFrame({
        "id": set_theme_count.index,
        "set_count": set_theme_count.values
    })

    merged_df = pd.merge(
        set_theme_count,
        themes_df,
        on="id"
    )

    plt.figure(figsize=(12, 6))

    plt.bar(
        merged_df["name"][:10],
        merged_df["set_count"][:10]
    )

    plt.xticks(rotation=45)
    plt.title("Top 10 LEGO Themes by Number of Sets")
    plt.xlabel("Theme")
    plt.ylabel("Number of Sets")

    plt.tight_layout()
    plt.savefig("static/top_themes.png")
    plt.close()

    # ANALYSIS 7: CORRELATION HEATMAP
    heatmap_df = sets_df.iloc[:-1][["year", "theme_id", "num_parts"]]
    heatmap_data = heatmap_df.corr()

    plt.figure(figsize=(6, 5))

    plt.imshow(heatmap_data, cmap="coolwarm", interpolation="nearest")

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(heatmap_data.columns)),
        heatmap_data.columns,
        rotation=45
    )

    plt.yticks(
        range(len(heatmap_data.columns)),
        heatmap_data.columns
    )

    # Display the correlation values inside each cell
    for i in range(len(heatmap_data.index)):
        for j in range(len(heatmap_data.columns)):
            plt.text(
                j,
                i,
                f"{heatmap_data.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                color="black"
            )

    plt.title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig("static/heatmap.png")
    plt.close()

    # SEND EVERYTHING TO HTML
    return render_template(
        "index.html",

        total_sets=total_sets,
        total_themes=total_themes,
        total_colours=total_colours,
        average_parts=average_parts,

        largest_set=largest_set,

        first_year_sets=first_year_sets.to_dict("records"),

        top5_largest=top5_largest,

        transparent=transparent,
        opaque=opaque,
    )


if __name__ == "__main__":
    app.run(debug=True)