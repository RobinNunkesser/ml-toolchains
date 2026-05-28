using System.Globalization;
using Italbytz.AI.Learning.Framework;
using Italbytz.AI.Learning.Learners;

if (args.Length < 2)
{
    Console.Error.WriteLine("Usage: NugetAiIrisClusteringEval <inputCsv> <outputLabels>");
    Environment.Exit(1);
}

var inputPath = args[0];
var outputPath = args[1];

var specification = CreateSpecification();
var dataset = DataSetFactory.FromString(File.ReadAllText(inputPath), specification, ",");

var learner = new KMeansLearner(k: 3, seed: 42);
learner.Train(dataset);

var labels = learner.Predict(dataset);
File.WriteAllLines(outputPath, labels);
Console.WriteLine($"nuget-ai-kmeans labels={labels.Length.ToString(CultureInfo.InvariantCulture)}");

static DataSetSpecification CreateSpecification()
{
    var specification = new DataSetSpecification();
    specification.DefineNumericAttribute("sepal_length");
    specification.DefineNumericAttribute("sepal_width");
    specification.DefineNumericAttribute("petal_length");
    specification.DefineNumericAttribute("petal_width");
    specification.DefineStringAttribute("species", ["setosa", "versicolor", "virginica"]);
    return specification;
}