using Microsoft.ML;
using Microsoft.ML.Data;
using Newtonsoft.Json.Linq;
using static System.Net.Mime.MediaTypeNames;


string _trainingFilePath = "C:\\Users\\PC\\source\\repos\\EmailSubjectClassifier\\EmailSubjectClassifier\\Models\\subjectsmodel.tsv";
// creating a new model from the training set, need to specify location to which i want to be saved
//its going to get saved into a zip file when it's created 
string _modelFilePath = "C:\\Users\\PC\\source\\repos\\EmailSubjectClassifier\\EmailSubjectClassifier\\Models\\model.zip";

// we need a global variable for Ml Context, similar to DbContext, it's the context for a machine learning operations you want to perform
MLContext _mlContext;
IDataView _trainingDataView;
ITransformer _model;

PredictionEngine<EmailSubject, DepartmentPrediction> _predictionEngine;

_mlContext = new MLContext(seed: 0);
_trainingDataView = _mlContext.Data.LoadFromTextFile<EmailSubject>(_trainingFilePath, hasHeader: true);
var pipeline = ProcessData();

var trainingPipeline = BuildAndTrainModel(_trainingDataView, pipeline);
SaveModelAsFile();

var result = PredictDepartmentForSubjectLine("New Invoice");

var keepRunning = true;
Console.WriteLine("Enter subject lines to predict. Type QUIT to close the app");
while (keepRunning)
{
    var subjectLine = Console.ReadLine();

    if (subjectLine == "QUIT" || subjectLine == "quit")
    {
        keepRunning = false;
    }
    else
    {
        Console.WriteLine(PredictDepartmentForSubjectLine(subjectLine));
    }
}

Console.ReadLine();

string PredictDepartmentForSubjectLine(string subjectLine)
{
    var model = _mlContext.Model.Load(_modelFilePath, out var modelInputSchema);
    var emailSubject = new EmailSubject()
    {
        Subject = subjectLine,
    };

    _predictionEngine = _mlContext.Model.CreatePredictionEngine<EmailSubject, DepartmentPrediction>(model);

    var result = _predictionEngine.Predict(emailSubject);

    return result.Department;
}
void SaveModelAsFile()
{
    _mlContext.Model.Save(_model, _trainingDataView.Schema, _modelFilePath);
}

/* preprocessing: creating a pipeline that can later be used to predict against when we've got incoming data.
 that will invlove extracting the data from the data view that we've created and then transforming it
in such a way that it can be used as part of this machine learning process. we're going to be returning a pipline and
this pipeline has a specific type it's of type IEstimator of ITransformer */
IEstimator<ITransformer> ProcessData()
{
    // converting using map key to value mapping the departmant value to a key called label, we're labelling this email subject with a departmant
    var pipeline = _mlContext.Transforms.Conversion.MapValueToKey(inputColumnName: "Department", outputColumnName: "Label")
        /* featurization is a means of transforming text into numerical vectors so we're simply representing this text the values of the text in the tsv file as a number which means that it's easier for a machine learning pipeline to look at the differences between those values because it's just looking at numerical values or vectors.
     Featurization being converting our text into a new numerical value
     Look into Vector Databases*/
        .Append(_mlContext.Transforms.Text.FeaturizeText(inputColumnName: "Subject", outputColumnName: "EmailSubjectFeaturized"))
        .Append(_mlContext.Transforms.Concatenate("Features", "EmailSubjectFeaturized"))
        .AppendCacheCheckpoint(_mlContext);//features category

    return pipeline;
}

IEstimator<ITransformer> BuildAndTrainModel(IDataView trainingDataView, IEstimator<ITransformer> pipeline)//passing dataView and pass pipline going to be used to build and train the model
{
    var trainingPipeline = pipeline.Append(_mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy("Label", "Features"))
        .Append(_mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

    _model = trainingPipeline.Fit(trainingDataView);

    return trainingPipeline;
}

//loading the dataset into the memory we need class EmailSubject
public class EmailSubject
{
    [LoadColumn(0)]
    public string Subject { get; set; }
    [LoadColumn(1)]
    public string Department { get; set; }
}

public class DepartmentPrediction
{
    [ColumnName("PredictedLabel")]
    public string? Department { get; set; }
}