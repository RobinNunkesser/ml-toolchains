using System.Text;
using Italbytz.AI.Learning;
using Italbytz.AI.Learning.Framework;
using Italbytz.AI.Learning.Inductive;
using Italbytz.AI.Learning.Learners;

var trainSet = RestaurantDataSetFactory.Create();
var fullSet = CreateCompleteRestaurantDataSet();

var inducedLearner = new DecisionTreeLearner();
inducedLearner.Train(trainSet);

var actualLearner = new DecisionTreeLearner(CreateActualRestaurantDecisionTree(), "Unable to classify");

var predTrain = inducedLearner.Predict(trainSet);
var yTrain = trainSet.Examples.Select(x => x.TargetValue()).ToArray();

var predFull = inducedLearner.Predict(fullSet);
var yFull = actualLearner.Predict(fullSet);

var m12 = (
    Accuracy: ClassificationMetrics.Accuracy(predTrain, yTrain),
    F1: ClassificationMetrics.BinaryF1(predTrain, yTrain, "Yes"));
var m9216 = (
    Accuracy: ClassificationMetrics.Accuracy(predFull, yFull),
    F1: ClassificationMetrics.BinaryF1(predFull, yFull, "Yes"));

Console.WriteLine("nuget-ai (DecisionTreeLearner)");
Console.WriteLine("Trained on 12 observations: yes");
Console.WriteLine($"Eval@12: acc={m12.Accuracy:F4}, f1={m12.F1:F4}");
Console.WriteLine($"Eval@9216: acc={m9216.Accuracy:F4}, f1={m9216.F1:F4}");

static IDataSet CreateCompleteRestaurantDataSet()
{
    var spec = RestaurantDataSetFactory.CreateSpecification();
    var attributes = spec.GetAttributeNames().ToArray();
    var dataString = new StringBuilder();
    IteratePossibleValues(spec, attributes, 0, string.Empty, dataString);
    return DataSetFactory.FromString(dataString.ToString(), spec, " ");
}

static void IteratePossibleValues(
    IDataSetSpecification spec,
    IReadOnlyList<string> attributes,
    int current,
    string line,
    StringBuilder dataString)
{
    if (current == attributes.Count - 1)
    {
        line += spec.GetPossibleAttributeValues(attributes[current]).First();
        dataString.AppendLine(line);
        return;
    }

    foreach (var value in spec.GetPossibleAttributeValues(attributes[current]))
    {
        IteratePossibleValues(
            spec,
            attributes,
            current + 1,
            line + value + " ",
            dataString);
    }
}

static DecisionTree CreateActualRestaurantDecisionTree()
{
    var raining = new DecisionTree("raining");
    raining.AddLeaf("Yes", "Yes");
    raining.AddLeaf("No", "No");

    var bar = new DecisionTree("bar");
    bar.AddLeaf("Yes", "Yes");
    bar.AddLeaf("No", "No");

    var friSat = new DecisionTree("fri/sat");
    friSat.AddLeaf("Yes", "Yes");
    friSat.AddLeaf("No", "No");

    var alternate2 = new DecisionTree("alternate");
    alternate2.AddNode("Yes", raining);
    alternate2.AddLeaf("No", "Yes");

    var reservation = new DecisionTree("reservation");
    reservation.AddNode("No", bar);
    reservation.AddLeaf("Yes", "Yes");

    var alternate1 = new DecisionTree("alternate");
    alternate1.AddNode("No", reservation);
    alternate1.AddNode("Yes", friSat);

    var hungry = new DecisionTree("hungry");
    hungry.AddLeaf("No", "Yes");
    hungry.AddNode("Yes", alternate2);

    var waitEstimate = new DecisionTree("wait_estimate");
    waitEstimate.AddLeaf(">60", "No");
    waitEstimate.AddNode("30-60", alternate1);
    waitEstimate.AddNode("10-30", hungry);
    waitEstimate.AddLeaf("0-10", "Yes");

    var patrons = new DecisionTree("patrons");
    patrons.AddLeaf("None", "No");
    patrons.AddLeaf("Some", "Yes");
    patrons.AddNode("Full", waitEstimate);

    return patrons;
}
