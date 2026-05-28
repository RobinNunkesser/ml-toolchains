using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Data;

if (args.Length < 2)
{
    Console.Error.WriteLine("Usage: MlnetFastTreeIrisEval <trainCsv> <testCsv>");
    Environment.Exit(1);
}

var trainPath = args[0];
var testPath = args[1];

var mlContext = new MLContext(seed: 42);

// Load CSVs as IDataView
var trainData = mlContext.Data.LoadFromTextFile<IrisRow>(
    trainPath,
    hasHeader: false,
    separatorChar: ',',
    allowQuoting: false
);

var testData = mlContext.Data.LoadFromTextFile<IrisRow>(
    testPath,
    hasHeader: false,
    separatorChar: ',',
    allowQuoting: false
);

// Build multiclass pipeline using OVA (One-vs-All) with LogisticRegression
var pipeline = mlContext.Transforms.Concatenate(
        "Features",
        nameof(IrisRow.SepalLengthBin),
        nameof(IrisRow.SepalWidthBin),
        nameof(IrisRow.PetalLengthBin),
        nameof(IrisRow.PetalWidthBin)
    )
    .Append(mlContext.Transforms.Conversion.MapValueToKey(
        outputColumnName: "Label",
        inputColumnName: nameof(IrisRow.Species),
        keyData: null
    ))
    .Append(mlContext.MulticlassClassification.Trainers.OneVersusAll(
        mlContext.BinaryClassification.Trainers.FastTree(
            labelColumnName: "Label",
            featureColumnName: "Features",
            numberOfLeaves: 4,
            numberOfTrees: 40,
            minimumExampleCountPerLeaf: 1,
            learningRate: 0.2
        )
    ));

// Train model
var model = pipeline.Fit(trainData);

// Evaluate
var predictions = model.Transform(testData);
var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "Label");

// Compute macro F1
var testDataEnumerator = mlContext.Data.CreateEnumerable<IrisRow>(testData, reuseRowObject: false).GetEnumerator();
var predictionEnumerator = mlContext.Data.CreateEnumerable<PredictionRowKey>(predictions, reuseRowObject: false).GetEnumerator();

var trueLabels = new List<string>();
var predLabels = new List<string>();

var classMapping = new Dictionary<uint, string>
{
    { 0, "Iris-setosa" },
    { 1, "Iris-versicolor" },
    { 2, "Iris-virginica" }
};

while (testDataEnumerator.MoveNext() && predictionEnumerator.MoveNext())
{
    trueLabels.Add(testDataEnumerator.Current.Species);
    var predLabel = predictionEnumerator.Current.PredictedLabel;
    predLabels.Add(classMapping.TryGetValue(predLabel, out var mapped) ? mapped : $"Unknown_{predLabel}");
}

var macroF1 = ComputeMacroF1(predLabels, trueLabels);

Console.WriteLine(
    $"mlnet-fasttree acc={metrics.MacroAccuracy.ToString("F4", CultureInfo.InvariantCulture)} " +
    $"f1_macro={macroF1.ToString("F4", CultureInfo.InvariantCulture)}"
);

// Debug: also output the predictions for Python to compute F1 correctly
var debugPath = Path.Combine(Path.GetDirectoryName(testPath) ?? "/tmp", "mlnet_predictions.txt");
try
{
    var lines = new List<string>();
    for (var i = 0; i < predLabels.Count; i++)
    {
        lines.Add($"{predLabels[i]},{trueLabels[i]}");
    }
    File.WriteAllLines(debugPath, lines);
    Console.Error.WriteLine($"Predictions written to: {debugPath}");
}
catch (Exception ex)
{
    Console.Error.WriteLine($"Failed to write predictions: {ex.Message}");
}

static double ComputeMacroF1(List<string> predictions, List<string> truth)
{
    var uniqueClasses = new HashSet<string>(truth);
    var f1Sum = 0.0;

    foreach (var klass in uniqueClasses)
    {
        var tp = 0;
        var fp = 0;
        var fn = 0;

        for (var i = 0; i < predictions.Count; i++)
        {
            var predictedPositive = predictions[i] == klass;
            var truePositive = truth[i] == klass;

            if (predictedPositive && truePositive)
            {
                tp++;
            }
            else if (predictedPositive && !truePositive)
            {
                fp++;
            }
            else if (!predictedPositive && truePositive)
            {
                fn++;
            }
        }

        var denominator = (2.0 * tp) + fp + fn;
        var f1 = denominator > 0.0 ? (2.0 * tp) / denominator : 0.0;
        f1Sum += f1;
    }

    return f1Sum / uniqueClasses.Count;
}

public class IrisRow
{
    [LoadColumn(0)]
    public float SepalLengthBin { get; set; }

    [LoadColumn(1)]
    public float SepalWidthBin { get; set; }

    [LoadColumn(2)]
    public float PetalLengthBin { get; set; }

    [LoadColumn(3)]
    public float PetalWidthBin { get; set; }

    [LoadColumn(4)]
    public string Species { get; set; } = string.Empty;
}

public class PredictionRowKey
{
    [ColumnName("PredictedLabel")]
    public uint PredictedLabel { get; set; }
}

