# EmailSubjectClassifier

A simple machine learning console application built with **ML.NET** that predicts which department an email subject belongs to based on its text.

<img width="731" height="345" alt="image" src="https://github.com/user-attachments/assets/569f9fb9-a779-4882-a0e0-8de8d29e1d0f" />
refetence:https://learn.microsoft.com/en-us/dotnet/machine-learning/tutorials/github-issue-classification

The model classifies email subjects into departments such as:

- IT
- Finance
- Sales
- HR

## Overview

This project demonstrates a basic **multiclass text classification** workflow using ML.NET.

The application:

- loads training data from a `.tsv` file
- transforms text into numerical features
- trains a classification model
- saves the trained model as a `.zip` file
- predicts the department for new email subject lines entered in the console

## How it works

The training dataset contains two columns:

- `Subject`
- `Department`

Example:

```tsv
Subject	Department
Cannot login to system after password reset	IT
Missing payment for invoice #45821	Finance
New lead interested in enterprise plan	Sales
Request for annual leave next month	HR
