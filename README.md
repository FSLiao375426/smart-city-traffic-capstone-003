# Smart City Traffic Intelligence | GPT-assisted learning case

This repository documents an exploratory project developed with GPT. It was not submitted to NUS. The official Canvas submission is [Capstone-002](https://github.com/FSLiao375426/smart-city-traffic-capstone).

**Question.** Given an allowed departure interval and assumed weather, which two-hour window has the lowest estimated traffic volume on this westbound I-94 corridor?

**Example.** In a saved weekday scenario with clear skies and 20°C, the prototype compared two-hour windows between 08:00 and 19:00. It ranked 10:00–12:00 first, at about 4,425 vehicles/hour. This compares traffic volume under the specified assumptions. It does not forecast live conditions, estimate journey time, or predict accidents. If historical support is too limited, the prototype can decline to recommend a window.

**What I would do differently.** Building the dashboard, models, API and monitoring simulation gave me several ways to explore the data, but it also made the project harder to explain and finish. Next time I would agree on one question, one saved example and one acceptance criterion before adding another component.

[Saved example](part3_machine_learning/results/recommendation/weekday_clear.json) · [Final report](part3_machine_learning/final_capstone_report.md) · [Architecture](ARCHITECTURE.md)

## Project workflow

```mermaid
flowchart TD
    Raw["Historical traffic and weather CSV"]
    Cleaning["Validate and aggregate observations"]
    Hourly["Hourly traffic and weather data"]
    Analysis["SQL, statistics and probability"]
    BI["Power BI dashboard<br/>separate Power Query preparation"]
    Features["Time and weather features"]
    Dataset["Supervised dataset<br/>and historical support"]
    Evaluation["Train, validate and evaluate models"]
    Bundle["Saved model, preprocessing<br/>and historical support"]
    Recommendation["Departure-window recommendation<br/>CLI and local Flask API"]
    Monitor["Separate offline input-drift simulation"]
    Raw --> Cleaning --> Hourly
    Raw --> BI
    Raw --> Analysis
    Hourly --> Analysis
    Hourly --> Features --> Dataset --> Evaluation --> Bundle
    Dataset --> Bundle
    Bundle --> Recommendation
    Bundle --> Monitor
```

The monitoring simulation compares inputs with saved reference data. It runs offline without live API requests or observed traffic outcomes.

## Data and analysis

The [source CSV](Metro_Interstate_Traffic_Volume.csv) contains 48,204 records from one westbound I-94 sensor near Minneapolis–St Paul (October 2012 to September 2018). The [cleaned data](data/processed/) count traffic once per distinct timestamp (40,575 in total), even when several weather labels apply. Nine full months are missing. Missing hours are excluded from traffic counts, and the source’s daylight-saving convention is unclear.

See the [Part 1 insights report](output/pdf/part1_data_analytics_insights_report.pdf), [analysis details](part1_data_analytics/README.md) and [Power BI file](part1_data_analytics/traffic_dashboard.pbix). The PBIX file requires Power BI Desktop.

## Models and evaluation

The [evaluation plan](part3_machine_learning/results/final_evaluation_plan.json) uses data through 2016 for training and 2017 for model selection. Across 6,533 observed hours in 2018, the random forest had a [mean absolute error of 241.54 vehicles/hour and R² of 0.9600](part3_machine_learning/results/final_2018/metrics.json). Individual errors can be larger. The evaluation used **same-hour observed weather**, so it does not measure forecast accuracy in advance.

The prototype holds assumed weather constant and ranks windows by mean hourly volume. For each hour, it counts training observations with the same hour, day type, holiday status and weather labels. Numerical values such as temperature need not match exactly. The [Squall example](part3_machine_learning/results/recommendation/rare_squall.json) shows what happens when no window meets the support threshold.

The separate classifier uses a traffic-and-weather proxy because the dataset contains no accident records. See the [bias and fairness report](part3_machine_learning/bias_and_fairness_report.md).

## Review and reproduce

**Use an isolated copy for full reproduction.** Pipeline, training, validation and packaging commands can overwrite generated data, logs, models or results. You can inspect saved results and portable MLflow exports without retraining. The original MLflow tracking database is omitted.

Use Python 3.11 and the pinned dependencies in each component’s requirements file.

- **Part 2** · [Pipeline and CLI instructions](part2_python/README.md) · [Pipeline report](output/pdf/part2_traffic_pipeline_report.pdf) · [ZIP](output/submission/capstone_part2.zip)
- **Part 3** · [Model, API and monitoring instructions](part3_machine_learning/README.md) · [ZIP](output/submission/capstone_part3.zip)

The Part 2 report predates the final train, validation and test split documented in the Part 3 evaluation plan.

## Dataset attribution

Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5X60B](https://doi.org/10.24432/C5X60B). The [dataset page](https://archive.ics.uci.edu/dataset/492/metro%2Binterstate%2Btraffic%2Bvolume) lists its licence as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
