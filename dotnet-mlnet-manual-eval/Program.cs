using System.Globalization;
using Italbytz.AI.ML;
using Italbytz.AI.ML.Core;
using Italbytz.AI.ML.Trainers;
using Microsoft.ML;
using Microsoft.ML.Data;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
CultureInfo.CurrentUICulture = CultureInfo.InvariantCulture;

var mlContext = new MLContext(seed: 42);

var train12 = BuildTrainingSet12().ToList();
var full9216 = BuildFullSet9216().ToList();

var data12Bool = mlContext.Data.LoadFromEnumerable(train12.Select(ToBoolRow));
var data9216Bool = mlContext.Data.LoadFromEnumerable(full9216.Select(ToBoolRow));

var fastTreePipeline = mlContext.Transforms.Concatenate(
        DefaultColumnNames.Features,
        nameof(RestaurantRowBool.Alternate),
        nameof(RestaurantRowBool.Bar),
    "fri/sat",
        nameof(RestaurantRowBool.Hungry),
        nameof(RestaurantRowBool.Patrons),
        nameof(RestaurantRowBool.Price),
        nameof(RestaurantRowBool.Raining),
        nameof(RestaurantRowBool.Reservation),
        nameof(RestaurantRowBool.Type),
    "wait_estimate")
    .Append(mlContext.BinaryClassification.Trainers.FastTree(
        labelColumnName: DefaultColumnNames.Label,
        featureColumnName: DefaultColumnNames.Features,
        numberOfLeaves: 4,
        numberOfTrees: 40,
        minimumExampleCountPerLeaf: 1,
        learningRate: 0.2));

var fastTreeModel = fastTreePipeline.Fit(data12Bool);
var exportDirectory = ResolveExportDirectory();
var graphvizDirectory = Path.Combine(exportDirectory, "graphviz");
var plantUmlDirectory = Path.Combine(exportDirectory, "plantuml");

Directory.CreateDirectory(graphvizDirectory);
Directory.CreateDirectory(plantUmlDirectory);

var graphvizTrees = fastTreeModel.ExportFastTreeRegressionTreesAsGraphviz();
var plantUmlTrees = fastTreeModel.ExportFastTreeRegressionTreesAsPlantUml();

for (var i = 0; i < graphvizTrees.Count; i++)
{
    var graphvizPath = Path.Combine(graphvizDirectory, $"tree-{i:D2}.dot");
    File.WriteAllText(graphvizPath, graphvizTrees[i]);
}

for (var i = 0; i < plantUmlTrees.Count; i++)
{
    var plantUmlPath = Path.Combine(plantUmlDirectory, $"tree-{i:D2}.puml");
    File.WriteAllText(plantUmlPath, plantUmlTrees[i]);
}

var fastTreeEval12 = mlContext.BinaryClassification.Evaluate(fastTreeModel.Transform(data12Bool));
var fastTreeEval9216 = mlContext.BinaryClassification.Evaluate(fastTreeModel.Transform(data9216Bool));

LookupMap<uint>[] lookupData = [new(0u), new(1u)];
var lookupDataView = mlContext.Data.LoadFromEnumerable(lookupData);

var data12Key = mlContext.Data.LoadFromEnumerable(train12.Select(ToKeyRow));
var data9216Key = mlContext.Data.LoadFromEnumerable(full9216.Select(ToKeyRow));

var decisionTreePipeline = mlContext.Transforms.Concatenate(
        DefaultColumnNames.Features,
        nameof(RestaurantRowKey.Alternate),
        nameof(RestaurantRowKey.Bar),
    "fri/sat",
        nameof(RestaurantRowKey.Hungry),
        nameof(RestaurantRowKey.Patrons),
        nameof(RestaurantRowKey.Price),
        nameof(RestaurantRowKey.Raining),
        nameof(RestaurantRowKey.Reservation),
        nameof(RestaurantRowKey.Type),
    "wait_estimate")
    .Append(mlContext.Transforms.Conversion.MapValueToKey(
        outputColumnName: DefaultColumnNames.Label,
        inputColumnName: "will_wait",
        keyData: lookupDataView))
    .Append(new DecisionTreeBinaryTrainer());

var decisionTreeModel = decisionTreePipeline.Fit(data12Key);
var decisionTreeEval12 = mlContext.BinaryClassification.Evaluate(decisionTreeModel.Transform(data12Key));
var decisionTreeEval9216 = mlContext.BinaryClassification.Evaluate(decisionTreeModel.Transform(data9216Key));

Console.WriteLine("ML.NET (manual pipeline, no split)");
Console.WriteLine("Trained on 12 observations: yes");
Console.WriteLine(
    $"FastTree Eval@12: acc={fastTreeEval12.Accuracy:F4}, f1={fastTreeEval12.F1Score:F4}");
Console.WriteLine(
    $"FastTree Eval@9216: acc={fastTreeEval9216.Accuracy:F4}, f1={fastTreeEval9216.F1Score:F4}");
Console.WriteLine(
    $"DecisionTreeBinaryTrainer Eval@12: acc={decisionTreeEval12.Accuracy:F4}, f1={decisionTreeEval12.F1Score:F4}");
Console.WriteLine(
    $"DecisionTreeBinaryTrainer Eval@9216: acc={decisionTreeEval9216.Accuracy:F4}, f1={decisionTreeEval9216.F1Score:F4}");
Console.WriteLine(
    $"FastTree exports: graphviz={graphvizTrees.Count}, plantuml={plantUmlTrees.Count}, dir={exportDirectory}");

static string ResolveExportDirectory()
{
    var current = new DirectoryInfo(AppContext.BaseDirectory);
    while (current is not null)
    {
        if (File.Exists(Path.Combine(current.FullName, "MlNetManualRestaurantEval.csproj")))
        {
            return Path.Combine(current.FullName, "exports");
        }

        current = current.Parent;
    }

    return Path.Combine(Directory.GetCurrentDirectory(), "fasttree-exports");
}

static IEnumerable<RestaurantCanonicalRow> BuildTrainingSet12()
{
    var rows = new[]
    {
        new RestaurantCanonicalRow(1, 0, 0, 1, 1, 2, 0, 1, 0, 0, 1),
        new RestaurantCanonicalRow(1, 0, 0, 1, 2, 0, 0, 0, 2, 2, 0),
        new RestaurantCanonicalRow(0, 1, 0, 0, 1, 0, 0, 0, 3, 0, 1),
        new RestaurantCanonicalRow(1, 0, 1, 1, 2, 0, 1, 0, 2, 1, 1),
        new RestaurantCanonicalRow(1, 0, 1, 0, 2, 2, 0, 1, 0, 3, 0),
        new RestaurantCanonicalRow(0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1),
        new RestaurantCanonicalRow(0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0),
        new RestaurantCanonicalRow(0, 0, 0, 1, 1, 1, 1, 1, 2, 0, 1),
        new RestaurantCanonicalRow(0, 1, 1, 0, 2, 0, 1, 0, 3, 3, 0),
        new RestaurantCanonicalRow(1, 1, 1, 1, 2, 2, 0, 1, 1, 1, 0),
        new RestaurantCanonicalRow(0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0),
        new RestaurantCanonicalRow(1, 1, 1, 1, 2, 0, 0, 0, 3, 2, 1)
    };

    return rows;
}

static IEnumerable<RestaurantCanonicalRow> BuildFullSet9216()
{
    for (var alternate = 0; alternate <= 1; alternate++)
    for (var bar = 0; bar <= 1; bar++)
    for (var friSat = 0; friSat <= 1; friSat++)
    for (var hungry = 0; hungry <= 1; hungry++)
    for (var patrons = 0; patrons <= 2; patrons++)
    for (var price = 0; price <= 2; price++)
    for (var raining = 0; raining <= 1; raining++)
    for (var reservation = 0; reservation <= 1; reservation++)
    for (var type = 0; type <= 3; type++)
    for (var waitEstimate = 0; waitEstimate <= 3; waitEstimate++)
    {
        var willWait = RestaurantDecisionRule(
            alternate,
            bar,
            friSat,
            hungry,
            patrons,
            price,
            raining,
            reservation,
            type,
            waitEstimate);

        yield return new RestaurantCanonicalRow(
            alternate,
            bar,
            friSat,
            hungry,
            patrons,
            price,
            raining,
            reservation,
            type,
            waitEstimate,
            willWait);
    }
}

static uint RestaurantDecisionRule(
    int alternate,
    int bar,
    int friSat,
    int hungry,
    int patrons,
    int price,
    int raining,
    int reservation,
    int type,
    int waitEstimate)
{
    if (patrons == 0) return 0;
    if (patrons == 1) return 1;

    if (waitEstimate == 3) return 0;
    if (waitEstimate == 0) return 1;

    if (waitEstimate == 1)
    {
        if (hungry == 0) return 1;
        return alternate == 1
            ? (raining == 1 ? 1u : 0u)
            : 1u;
    }

    if (alternate == 0)
    {
        return reservation == 1
            ? 1u
            : (bar == 1 ? 1u : 0u);
    }

    return friSat == 1 ? 1u : 0u;
}

static RestaurantRowBool ToBoolRow(RestaurantCanonicalRow x) => new()
{
    Alternate = x.Alternate,
    Bar = x.Bar,
    FriSat = x.FriSat,
    Hungry = x.Hungry,
    Patrons = x.Patrons,
    Price = x.Price,
    Raining = x.Raining,
    Reservation = x.Reservation,
    Type = x.Type,
    WaitEstimate = x.WaitEstimate,
    Label = x.WillWait == 1
};

static RestaurantRowKey ToKeyRow(RestaurantCanonicalRow x) => new()
{
    Alternate = x.Alternate,
    Bar = x.Bar,
    FriSat = x.FriSat,
    Hungry = x.Hungry,
    Patrons = x.Patrons,
    Price = x.Price,
    Raining = x.Raining,
    Reservation = x.Reservation,
    Type = x.Type,
    WaitEstimate = x.WaitEstimate,
    WillWait = x.WillWait
};

internal sealed record RestaurantCanonicalRow(
    float Alternate,
    float Bar,
    float FriSat,
    float Hungry,
    float Patrons,
    float Price,
    float Raining,
    float Reservation,
    float Type,
    float WaitEstimate,
    uint WillWait);

internal sealed class RestaurantRowBool
{
    [LoadColumn(0)] public float Alternate { get; set; }
    [LoadColumn(1)] public float Bar { get; set; }
    [LoadColumn(2), ColumnName("fri/sat")] public float FriSat { get; set; }
    [LoadColumn(3)] public float Hungry { get; set; }
    [LoadColumn(4)] public float Patrons { get; set; }
    [LoadColumn(5)] public float Price { get; set; }
    [LoadColumn(6)] public float Raining { get; set; }
    [LoadColumn(7)] public float Reservation { get; set; }
    [LoadColumn(8)] public float Type { get; set; }
    [LoadColumn(9), ColumnName("wait_estimate")] public float WaitEstimate { get; set; }

    [ColumnName(DefaultColumnNames.Label)] public bool Label { get; set; }
}

internal sealed class RestaurantRowKey
{
    [LoadColumn(0)] public float Alternate { get; set; }
    [LoadColumn(1)] public float Bar { get; set; }
    [LoadColumn(2), ColumnName("fri/sat")] public float FriSat { get; set; }
    [LoadColumn(3)] public float Hungry { get; set; }
    [LoadColumn(4)] public float Patrons { get; set; }
    [LoadColumn(5)] public float Price { get; set; }
    [LoadColumn(6)] public float Raining { get; set; }
    [LoadColumn(7)] public float Reservation { get; set; }
    [LoadColumn(8)] public float Type { get; set; }
    [LoadColumn(9), ColumnName("wait_estimate")] public float WaitEstimate { get; set; }

    [LoadColumn(10), ColumnName("will_wait")] public uint WillWait { get; set; }
}

internal sealed class LookupMap<T>
{
    public T Value { get; set; }

    public LookupMap(T value)
    {
        Value = value;
    }
}
