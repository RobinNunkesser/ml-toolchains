using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;

if (args.Length < 2)
{
    Console.Error.WriteLine("Usage: MlnetKMeansIrisEval <inputCsv> <outputLabels>");
    Environment.Exit(1);
}

var inputPath = args[0];
var outputPath = args[1];

var mlContext = new MLContext(seed: 42);
var data = mlContext.Data.LoadFromTextFile<IrisClusteringRow>(
    inputPath,
    hasHeader: false,
    separatorChar: ',',
    allowQuoting: false);

var pipeline = mlContext.Transforms.Concatenate(
        "Features",
        nameof(IrisClusteringRow.SepalLength),
        nameof(IrisClusteringRow.SepalWidth),
        nameof(IrisClusteringRow.PetalLength),
        nameof(IrisClusteringRow.PetalWidth))
    .Append(mlContext.Clustering.Trainers.KMeans(
        featureColumnName: "Features",
        numberOfClusters: 3));

var model = pipeline.Fit(data);
var predictions = model.Transform(data);
var labels = mlContext.Data.CreateEnumerable<ClusterPrediction>(predictions, reuseRowObject: false)
    .Select(row => (row.PredictedLabel - 1u).ToString(CultureInfo.InvariantCulture))
    .ToArray();

File.WriteAllLines(outputPath, labels);
Console.WriteLine($"mlnet-kmeans labels={labels.Length.ToString(CultureInfo.InvariantCulture)}");

public class IrisClusteringRow
{
    [LoadColumn(0)]
    public float SepalLength { get; set; }

    [LoadColumn(1)]
    public float SepalWidth { get; set; }

    [LoadColumn(2)]
    public float PetalLength { get; set; }

    [LoadColumn(3)]
    public float PetalWidth { get; set; }

    [LoadColumn(4)]
    public string Species { get; set; } = string.Empty;
}

public class ClusterPrediction
{
    [ColumnName("PredictedLabel")]
    public uint PredictedLabel { get; set; }
}