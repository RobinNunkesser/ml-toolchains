using System.Globalization;
using Italbytz.AI.Learning.Framework;
using Italbytz.AI.Learning.Learners;

if (args.Length < 2)
{
    Console.Error.WriteLine("Usage: NugetAiIrisRegressionEval <trainCsv> <testCsv>");
    Environment.Exit(1);
}

var trainPath = args[0];
var testPath = args[1];

var specification = CreateSpecification();
var trainSet = DataSetFactory.FromString(File.ReadAllText(trainPath), specification, ",");
var testSet = DataSetFactory.FromString(File.ReadAllText(testPath), specification, ",");

var learner = new LinearRegressionLearner();
learner.Train(trainSet);

var predictions = testSet.Examples
    .Select(example => double.Parse(learner.Predict(example), CultureInfo.InvariantCulture))
    .ToArray();
var truth = testSet.Examples
    .Select(example => double.Parse(example.TargetValue(), CultureInfo.InvariantCulture))
    .ToArray();

var mae = learner.MeanAbsoluteError(testSet);
var r2 = learner.RSquared(testSet);
var rmse = ComputeRmse(predictions, truth);

Console.WriteLine(
    $"nuget-ai-linear-regression rmse={rmse.ToString("F4", CultureInfo.InvariantCulture)} " +
    $"mae={mae.ToString("F4", CultureInfo.InvariantCulture)} " +
    $"r2={r2.ToString("F4", CultureInfo.InvariantCulture)}");

static DataSetSpecification CreateSpecification()
{
    var specification = new DataSetSpecification();
    specification.DefineNumericAttribute("sepal_length");
    specification.DefineNumericAttribute("petal_length");
    return specification;
}

static double ComputeRmse(IReadOnlyList<double> prediction, IReadOnlyList<double> truth)
{
    if (prediction.Count == 0)
    {
        return 0.0;
    }

    var mse = 0.0;
    for (var i = 0; i < prediction.Count; i++)
    {
        var diff = prediction[i] - truth[i];
        mse += diff * diff;
    }

    return Math.Sqrt(mse / prediction.Count);
}