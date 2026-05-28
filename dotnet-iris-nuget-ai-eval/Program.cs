using System.Globalization;
using Italbytz.AI.Learning;
using Italbytz.AI.Learning.Framework;
using Italbytz.AI.Learning.Learners;

if (args.Length < 2)
{
    Console.Error.WriteLine("Usage: NugetAiIrisEval <trainCsv> <testCsv>");
    Environment.Exit(1);
}

var trainPath = args[0];
var testPath = args[1];

var specification = IrisDataSetFactory.CreateBinnedSpecification();
var trainSet = DataSetFactory.FromString(File.ReadAllText(trainPath), specification, ",");
var testSet = DataSetFactory.FromString(File.ReadAllText(testPath), specification, ",");

var learner = new DecisionTreeLearner();
learner.Train(trainSet);

var prediction = learner.Predict(testSet);
var truth = testSet.Examples.Select(example => example.TargetValue()).ToArray();

var accuracy = ClassificationMetrics.Accuracy(prediction, truth);
var macroF1 = ClassificationMetrics.MacroF1(
    prediction,
    truth,
    specification.GetPossibleAttributeValues("species").ToArray());

Console.WriteLine($"nuget-ai (DecisionTreeLearner) acc={accuracy.ToString("F4", CultureInfo.InvariantCulture)} f1_macro={macroF1.ToString("F4", CultureInfo.InvariantCulture)}");
