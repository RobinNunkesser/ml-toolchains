using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;

if (args.Length < 2)
{
    Console.Error.WriteLine("Usage: MlnetOlsIrisRegressionEval <trainCsv> <testCsv>");
    Environment.Exit(1);
}

var trainPath = args[0];
var testPath = args[1];

var mlContext = new MLContext(seed: 42);

var trainData = mlContext.Data.LoadFromTextFile<IrisRegressionRow>(
    trainPath,
    hasHeader: false,
    separatorChar: ',',
    allowQuoting: false);

var testData = mlContext.Data.LoadFromTextFile<IrisRegressionRow>(
    testPath,
    hasHeader: false,
    separatorChar: ',',
    allowQuoting: false);

var pipeline = mlContext.Transforms.Concatenate("Features", nameof(IrisRegressionRow.SepalLength))
    .Append(mlContext.Regression.Trainers.Sdca(
        labelColumnName: nameof(IrisRegressionRow.PetalLength),
        featureColumnName: "Features"));

var model = pipeline.Fit(trainData);
var predictions = model.Transform(testData);
var metrics = mlContext.Regression.Evaluate(predictions, labelColumnName: nameof(IrisRegressionRow.PetalLength));

Console.WriteLine(
    $"mlnet-linear rmse={metrics.RootMeanSquaredError.ToString("F4", CultureInfo.InvariantCulture)} " +
    $"mae={metrics.MeanAbsoluteError.ToString("F4", CultureInfo.InvariantCulture)} " +
    $"r2={metrics.RSquared.ToString("F4", CultureInfo.InvariantCulture)}");

public class IrisRegressionRow
{
    [LoadColumn(0)]
    public float SepalLength { get; set; }

    [LoadColumn(1)]
    public float PetalLength { get; set; }
}