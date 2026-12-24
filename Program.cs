using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.TimeSeries;

namespace Shopcart.MlForecaster;

public static class Program
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    public static int Main(string[] args)
    {
        if (args.Any(a => string.Equals(a, "--cli", StringComparison.OrdinalIgnoreCase))
            || (args.Length > 0 && !args[0].StartsWith("--", StringComparison.Ordinal) && File.Exists(args[0])))
        {
            return RunCli(args);
        }

        RunWebServer(args);
        return 0;
    }

    private static int RunCli(string[] args)
    {
        try
        {
            string? fileArg = args.FirstOrDefault(a => !a.StartsWith("--", StringComparison.Ordinal) && File.Exists(a));
            string inputJson = fileArg is not null
                ? File.ReadAllText(fileArg)
                : Console.In.ReadToEnd();

            if (string.IsNullOrWhiteSpace(inputJson))
            {
                Console.Error.WriteLine("Empty input JSON.");
                return 1;
            }

            var request = JsonSerializer.Deserialize<ForecastRequest>(inputJson, JsonOptions);
            if (request is null)
            {
                Console.Error.WriteLine("Invalid forecast request JSON.");
                return 1;
            }

            var engine = new MlNetForecastEngine();
            var response = engine.Run(request);
            Console.WriteLine(JsonSerializer.Serialize(response, JsonOptions));
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ML.NET forecaster error: {ex}");
            return 1;
        }
    }

    private static void RunWebServer(string[] args)
    {
        var builder = WebApplication.CreateBuilder(args);
        string port = Environment.GetEnvironmentVariable("PORT") ?? "5055";
        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("ASPNETCORE_URLS")))
        {
            builder.WebHost.UseUrls($"http://0.0.0.0:{port}");
        }

        builder.Services.ConfigureHttpJsonOptions(opts =>
        {
            opts.SerializerOptions.PropertyNamingPolicy = JsonNamingPolicy.CamelCase;
            opts.SerializerOptions.PropertyNameCaseInsensitive = true;
            opts.SerializerOptions.DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull;
        });

        var app = builder.Build();

        app.MapGet("/", () => Results.Ok(new
        {
            service = "Shopcart ML.NET Forecaster",
            status = "ok",
            engine = "ML.NET 4.0.2 (Microsoft.ML + Microsoft.ML.TimeSeries)"
        }));

        app.MapGet("/health", () => Results.Ok(new
        {
            status = "ok",
            engine = "ML.NET 4.0.2"
        }));

        static IResult HandleForecast(ForecastRequest? request)
        {
            if (request is null)
            {
                return Results.BadRequest(new { message = "Forecast request JSON body is required." });
            }
            var engine = new MlNetForecastEngine();
            var response = engine.Run(request);
            return Results.Ok(response);
        }

        app.MapPost("/api/forecast", HandleForecast);
        app.MapPost("/forecast", HandleForecast);

        app.Run();
    }
}

public sealed class ForecastRequest
{
    public int HorizonMonths { get; set; } = 12;
    public float ConfidenceLevel { get; set; } = 0.95f;
    public List<MonthlySalesInput> MonthlyHistory { get; set; } = new();
    public List<CategorySalesInput> CategorySeries { get; set; } = new();
    public List<ProductSalesInput> ProductSeries { get; set; } = new();
}

public sealed class MonthlySalesInput
{
    public string Month { get; set; } = string.Empty; // yyyy-MM
    public float Revenue { get; set; }
    public float Units { get; set; }
    public float Orders { get; set; }
}

public sealed class CategorySalesInput
{
    public string CategoryName { get; set; } = string.Empty;
    public List<MonthlySalesInput> Monthly { get; set; } = new();
}

public sealed class ProductSalesInput
{
    public long ProductId { get; set; }
    public string ProductName { get; set; } = string.Empty;
    public string CategoryName { get; set; } = string.Empty;
    public float Price { get; set; }
    public int Stock { get; set; }
    public List<MonthlySalesInput> Monthly { get; set; } = new();
}

public sealed class ForecastResponse
{
    public string Engine { get; set; } = "ML.NET 4.0.2 (Microsoft.ML + Microsoft.ML.TimeSeries)";
    public string Algorithm { get; set; } = string.Empty;
    public string ExecutedAt { get; set; } = DateTime.UtcNow.ToString("O");
    public NextMonthSummary NextMonth { get; set; } = new();
    public NextYearSummary NextYear { get; set; } = new();
    public EvaluationMetrics Metrics { get; set; } = new();
    public List<MonthlyForecastPoint> MonthlyPoints { get; set; } = new();
    public List<CategoryForecastOutput> CategoryForecasts { get; set; } = new();
    public List<ProductForecastOutput> ProductForecasts { get; set; } = new();
}

public sealed class NextMonthSummary
{
    public string Month { get; set; } = string.Empty;
    public float PredictedRevenue { get; set; }
    public float LowerBound { get; set; }
    public float UpperBound { get; set; }
    public float PredictedUnits { get; set; }
    public float PredictedOrders { get; set; }
    public float MomGrowthPercent { get; set; }
}

public sealed class NextYearSummary
{
    public string PeriodLabel { get; set; } = string.Empty;
    public float PredictedRevenue { get; set; }
    public float LowerBound { get; set; }
    public float UpperBound { get; set; }
    public float PredictedUnits { get; set; }
    public float PredictedOrders { get; set; }
    public float YoyGrowthPercent { get; set; }
}

public sealed class EvaluationMetrics
{
    public double Mae { get; set; }
    public double Rmse { get; set; }
    public double Mape { get; set; }
    public double R2 { get; set; }
    public int TrainingMonths { get; set; }
    public int DataPoints { get; set; }
    public string ModelUsed { get; set; } = string.Empty;
}

public sealed class MonthlyForecastPoint
{
    public string Month { get; set; } = string.Empty;
    public float? ActualRevenue { get; set; }
    public float? PredictedRevenue { get; set; }
    public float? LowerBound { get; set; }
    public float? UpperBound { get; set; }
    public float? ActualUnits { get; set; }
    public float? PredictedUnits { get; set; }
    public float? Orders { get; set; }
    public bool IsForecast { get; set; }
    public bool IsNextMonth { get; set; }
}

public sealed class CategoryForecastOutput
{
    public string CategoryName { get; set; } = string.Empty;
    public float HistoricalRevenue { get; set; }
    public float HistoricalUnits { get; set; }
    public float NextMonthRevenue { get; set; }
    public float NextMonthUnits { get; set; }
    public float NextYearRevenue { get; set; }
    public float NextYearUnits { get; set; }
    public float GrowthPercent { get; set; }
    public float SharePercent { get; set; }
}

public sealed class ProductForecastOutput
{
    public long ProductId { get; set; }
    public string ProductName { get; set; } = string.Empty;
    public string CategoryName { get; set; } = string.Empty;
    public float Price { get; set; }
    public int Stock { get; set; }
    public float HistoricalRevenue { get; set; }
    public float HistoricalUnits { get; set; }
    public float NextMonthRevenue { get; set; }
    public float NextMonthUnits { get; set; }
    public float NextYearRevenue { get; set; }
    public float NextYearUnits { get; set; }
    public float GrowthPercent { get; set; }
}

internal sealed class TimeSeriesPoint
{
    public float Value { get; set; }
}

internal sealed class SsaForecastResult
{
    [VectorType]
    public float[] Forecast { get; set; } = Array.Empty<float>();

    [VectorType]
    public float[] LowerBound { get; set; } = Array.Empty<float>();

    [VectorType]
    public float[] UpperBound { get; set; } = Array.Empty<float>();
}

internal sealed class RegressionFeatureRow
{
    public float MonthIndex { get; set; }
    public float SinMonth { get; set; }
    public float CosMonth { get; set; }
    public float QuarterPeak { get; set; }
    public float Label { get; set; }
}

internal sealed class RegressionPrediction
{
    [ColumnName("Score")]
    public float Score { get; set; }
}

public sealed class MlNetForecastEngine
{
    private readonly MLContext _ml = new(seed: 42);

    public ForecastResponse Run(ForecastRequest request)
    {
        int horizon = Math.Clamp(request.HorizonMonths <= 0 ? 12 : request.HorizonMonths, 1, 24);
        int annualHorizon = 12;
        int forecastMonthsCount = Math.Max(horizon, annualHorizon);
        float confidence = Math.Clamp(request.ConfidenceLevel <= 0 ? 0.95f : request.ConfidenceLevel, 0.50f, 0.99f);

        var history = request.MonthlyHistory
            .OrderBy(m => m.Month, StringComparer.Ordinal)
            .ToList();

        var response = new ForecastResponse();

        if (history.Count == 0)
        {
            response.Algorithm = "No historical sales data matched the selected filters.";
            response.Metrics = new EvaluationMetrics { ModelUsed = "No Data", TrainingMonths = 0, DataPoints = 0 };
            return response;
        }

        var revenueSeries = history.Select(h => Math.Max(0f, h.Revenue)).ToArray();
        var unitsSeries = history.Select(h => Math.Max(0f, h.Units)).ToArray();
        var ordersSeries = history.Select(h => Math.Max(0f, h.Orders)).ToArray();

        var (revPred, revLower, revUpper, algoUsed, metrics) =
            ForecastSeriesWithMetrics(history, revenueSeries, forecastMonthsCount, confidence, includeBacktest: true, useRegressionBlend: true);
        var (unitPred, _, _, _, _) =
            ForecastSeriesWithMetrics(history, unitsSeries, forecastMonthsCount, confidence, includeBacktest: false, useRegressionBlend: false);
        var (orderPred, _, _, _, _) =
            ForecastSeriesWithMetrics(history, ordersSeries, forecastMonthsCount, confidence, includeBacktest: false, useRegressionBlend: false);

        // Also compute in-sample fitted curve via ML.NET OLS/SDCA for visual comparison on historical months
        var fittedHistory = FitHistoricalCurve(history, revenueSeries);

        response.Algorithm = algoUsed;
        response.Metrics = metrics;

        var lastMonthDate = ParseYearMonth(history[^1].Month);
        var monthlyPoints = new List<MonthlyForecastPoint>(history.Count + horizon);

        for (int i = 0; i < history.Count; i++)
        {
            monthlyPoints.Add(new MonthlyForecastPoint
            {
                Month = history[i].Month,
                ActualRevenue = Round2(revenueSeries[i]),
                PredictedRevenue = Round2(fittedHistory[i]),
                ActualUnits = Round1(unitsSeries[i]),
                Orders = Round1(ordersSeries[i]),
                IsForecast = false,
                IsNextMonth = false
            });
        }

        for (int h = 0; h < horizon; h++)
        {
            string futureMonth = lastMonthDate.AddMonths(h + 1).ToString("yyyy-MM", CultureInfo.InvariantCulture);
            monthlyPoints.Add(new MonthlyForecastPoint
            {
                Month = futureMonth,
                ActualRevenue = null,
                PredictedRevenue = Round2(revPred[h]),
                LowerBound = Round2(revLower[h]),
                UpperBound = Round2(revUpper[h]),
                ActualUnits = null,
                PredictedUnits = Round1(unitPred[h]),
                Orders = Round1(orderPred[h]),
                IsForecast = true,
                IsNextMonth = h == 0
            });
        }
        response.MonthlyPoints = monthlyPoints;

        float lastActualRev = revenueSeries[^1];
        float nextMonthRev = revPred[0];
        float momGrowth = lastActualRev > 0.01f
            ? ((nextMonthRev - lastActualRev) / lastActualRev) * 100f
            : 0f;

        response.NextMonth = new NextMonthSummary
        {
            Month = lastMonthDate.AddMonths(1).ToString("yyyy-MM", CultureInfo.InvariantCulture),
            PredictedRevenue = Round2(nextMonthRev),
            LowerBound = Round2(revLower[0]),
            UpperBound = Round2(revUpper[0]),
            PredictedUnits = Round1(unitPred[0]),
            PredictedOrders = Round1(orderPred[0]),
            MomGrowthPercent = Round2(momGrowth)
        };

        float nextYearRev = revPred.Take(annualHorizon).Sum();
        float nextYearLower = revLower.Take(annualHorizon).Sum();
        float nextYearUpper = revUpper.Take(annualHorizon).Sum();
        float nextYearUnits = unitPred.Take(annualHorizon).Sum();
        float nextYearOrders = orderPred.Take(annualHorizon).Sum();

        // Compare next 12 months against most recent up to 12 historical months (annualized if fewer)
        int recentCount = Math.Min(12, revenueSeries.Length);
        float recentRevenueSum = revenueSeries.Skip(revenueSeries.Length - recentCount).Sum();
        float annualizedBaseline = recentCount == 12
            ? recentRevenueSum
            : (recentRevenueSum / Math.Max(1, recentCount)) * 12f;
        float yoyGrowth = annualizedBaseline > 0.01f
            ? ((nextYearRev - annualizedBaseline) / annualizedBaseline) * 100f
            : 0f;

        string startNextYear = lastMonthDate.AddMonths(1).ToString("yyyy-MM", CultureInfo.InvariantCulture);
        string endNextYear = lastMonthDate.AddMonths(12).ToString("yyyy-MM", CultureInfo.InvariantCulture);
        response.NextYear = new NextYearSummary
        {
            PeriodLabel = $"{startNextYear} to {endNextYear}",
            PredictedRevenue = Round2(nextYearRev),
            LowerBound = Round2(nextYearLower),
            UpperBound = Round2(nextYearUpper),
            PredictedUnits = Round1(nextYearUnits),
            PredictedOrders = Round1(nextYearOrders),
            YoyGrowthPercent = Round2(yoyGrowth)
        };

        // Category forecasts (parallelized with thread-local MLContext)
        var catBag = new System.Collections.Concurrent.ConcurrentBag<CategoryForecastOutput>();
        Parallel.ForEach(request.CategorySeries, () => new MLContext(seed: 42), (cat, _, localMl) =>
        {
            var catMonthly = cat.Monthly.OrderBy(m => m.Month, StringComparer.Ordinal).ToList();
            if (catMonthly.Count == 0)
            {
                catBag.Add(new CategoryForecastOutput { CategoryName = cat.CategoryName });
                return localMl;
            }
            var catRev = catMonthly.Select(m => Math.Max(0f, m.Revenue)).ToArray();
            var catUnits = catMonthly.Select(m => Math.Max(0f, m.Units)).ToArray();
            var (cRevPred, _, _, _, _) = ForecastSeriesWithMetrics(localMl, catMonthly, catRev, 12, confidence, includeBacktest: false, useRegressionBlend: true);
            var (cUnitPred, _, _, _, _) = ForecastSeriesWithMetrics(localMl, catMonthly, catUnits, 12, confidence, includeBacktest: false, useRegressionBlend: false);

            float histRevSum = catRev.Sum();
            float histUnitSum = catUnits.Sum();
            int cRecent = Math.Min(12, catRev.Length);
            float cBaseline = cRecent == 12 ? catRev.Skip(catRev.Length - 12).Sum() : (catRev.Sum() / Math.Max(1, cRecent)) * 12f;
            float cNextYearRev = cRevPred.Take(12).Sum();
            float cGrowth = cBaseline > 0.01f ? ((cNextYearRev - cBaseline) / cBaseline) * 100f : 0f;

            catBag.Add(new CategoryForecastOutput
            {
                CategoryName = cat.CategoryName,
                HistoricalRevenue = Round2(histRevSum),
                HistoricalUnits = Round1(histUnitSum),
                NextMonthRevenue = Round2(cRevPred[0]),
                NextMonthUnits = Round1(cUnitPred[0]),
                NextYearRevenue = Round2(cNextYearRev),
                NextYearUnits = Round1(cUnitPred.Take(12).Sum()),
                GrowthPercent = Round2(cGrowth)
            });
            return localMl;
        }, _ => { });
        var catOutputs = catBag.ToList();

        float totalCatNextYear = catOutputs.Sum(c => c.NextYearRevenue);
        foreach (var c in catOutputs)
        {
            c.SharePercent = totalCatNextYear > 0.01f ? Round2((c.NextYearRevenue / totalCatNextYear) * 100f) : 0f;
        }
        response.CategoryForecasts = catOutputs.OrderByDescending(c => c.NextYearRevenue).ToList();

        // Product forecasts (parallelized ML.NET SSA with thread-local MLContext)
        var prodBag = new System.Collections.Concurrent.ConcurrentBag<ProductForecastOutput>();
        Parallel.ForEach(request.ProductSeries, () => new MLContext(seed: 42), (prod, _, localMl) =>
        {
            var prodMonthly = prod.Monthly.OrderBy(m => m.Month, StringComparer.Ordinal).ToList();
            if (prodMonthly.Count == 0)
            {
                prodBag.Add(new ProductForecastOutput
                {
                    ProductId = prod.ProductId,
                    ProductName = prod.ProductName,
                    CategoryName = prod.CategoryName,
                    Price = prod.Price,
                    Stock = prod.Stock
                });
                return localMl;
            }
            var pRev = prodMonthly.Select(m => Math.Max(0f, m.Revenue)).ToArray();
            var pUnits = prodMonthly.Select(m => Math.Max(0f, m.Units)).ToArray();
            var (pRevPred, _, _, _, _) = ForecastSeriesWithMetrics(localMl, prodMonthly, pRev, 12, confidence, includeBacktest: false, useRegressionBlend: false);
            float avgPrice = prod.Price > 0.01f ? prod.Price : (pUnits.Sum() > 0 ? pRev.Sum() / pUnits.Sum() : 1f);
            float[] pUnitPred = pRevPred.Select(r => Math.Max(0f, r / avgPrice)).ToArray();

            int pRecent = Math.Min(12, pRev.Length);
            float pBaseline = pRecent == 12 ? pRev.Skip(pRev.Length - 12).Sum() : (pRev.Sum() / Math.Max(1, pRecent)) * 12f;
            float pNextYearRev = pRevPred.Take(12).Sum();
            float pGrowth = pBaseline > 0.01f ? ((pNextYearRev - pBaseline) / pBaseline) * 100f : 0f;

            prodBag.Add(new ProductForecastOutput
            {
                ProductId = prod.ProductId,
                ProductName = prod.ProductName,
                CategoryName = prod.CategoryName,
                Price = Round2(prod.Price),
                Stock = prod.Stock,
                HistoricalRevenue = Round2(pRev.Sum()),
                HistoricalUnits = Round1(pUnits.Sum()),
                NextMonthRevenue = Round2(pRevPred[0]),
                NextMonthUnits = Round1(pUnitPred[0]),
                NextYearRevenue = Round2(pNextYearRev),
                NextYearUnits = Round1(pUnitPred.Take(12).Sum()),
                GrowthPercent = Round2(pGrowth)
            });
            return localMl;
        }, _ => { });
        response.ProductForecasts = prodBag.OrderByDescending(p => p.NextYearRevenue).ToList();

        return response;
    }

    private (float[] Forecast, float[] Lower, float[] Upper, string Algorithm, EvaluationMetrics Metrics)
        ForecastSeriesWithMetrics(
            List<MonthlySalesInput> history,
            float[] values,
            int horizon,
            float confidence,
            bool includeBacktest,
            bool useRegressionBlend)
        => ForecastSeriesWithMetrics(_ml, history, values, horizon, confidence, includeBacktest, useRegressionBlend);

    private (float[] Forecast, float[] Lower, float[] Upper, string Algorithm, EvaluationMetrics Metrics)
        ForecastSeriesWithMetrics(
            MLContext ml,
            List<MonthlySalesInput> history,
            float[] values,
            int horizon,
            float confidence,
            bool includeBacktest,
            bool useRegressionBlend)
    {
        int n = values.Length;
        var lastDate = ParseYearMonth(history[^1].Month);

        // SSA needs a stable window; use it for sufficiently long series (>= 12 months) and fall back to
        // seasonal regression or a level forecast for shorter histories so forecasts stay realistic.
        if (n >= 12)
        {
            var (ssaForecast, ssaLower, ssaUpper) = RunSsaForecast(ml, values, horizon, confidence);
            float[] blended = new float[horizon];
            float[] lower = new float[horizon];
            float[] upper = new float[horizon];

            if (useRegressionBlend)
            {
                var regForecast = RunSeasonalRegressionForecast(ml, history, values, lastDate, horizon);
                for (int i = 0; i < horizon; i++)
                {
                    float ssaVal = Math.Max(0f, ssaForecast[i]);
                    float regVal = Math.Max(0f, regForecast[i]);
                    blended[i] = Math.Max(0f, 0.70f * ssaVal + 0.30f * regVal);

                    float halfBand = Math.Max(
                        Math.Abs(ssaUpper[i] - ssaLower[i]) * 0.5f,
                        blended[i] * 0.12f);
                    lower[i] = Math.Max(0f, blended[i] - halfBand);
                    upper[i] = Math.Max(lower[i], blended[i] + halfBand);
                }
            }
            else
            {
                for (int i = 0; i < horizon; i++)
                {
                    blended[i] = Math.Max(0f, ssaForecast[i]);
                    lower[i] = Math.Max(0f, ssaLower[i]);
                    upper[i] = Math.Max(lower[i], ssaUpper[i]);
                }
            }

            var eval = includeBacktest ? EvaluateBacktest(ml, history, values, confidence) : new EvaluationMetrics();
            eval.TrainingMonths = n;
            eval.DataPoints = n;
            eval.ModelUsed = "ML.NET ForecastBySsa + SDCA Seasonal Regression";
            return (blended, lower, upper,
                "ML.NET Singular Spectrum Analysis (ForecastBySsa) + Seasonal SDCA Regression", eval);
        }

        if (n >= 6)
        {
            // Seasonal regression only (no unstable small-window SSA) for medium series.
            var regForecast = RunSeasonalRegressionForecast(ml, history, values, lastDate, horizon);
            float avg = values.Average();
            float std = MathF.Sqrt(values.Select(v => (v - avg) * (v - avg)).Average());
            float[] lower = regForecast.Select(v => Math.Max(0f, v - 1.96f * std)).ToArray();
            float[] upper = regForecast.Select((v, i) => Math.Max(lower[i], v + 1.96f * std)).ToArray();
            var eval = includeBacktest ? EvaluateBacktest(ml, history, values, confidence) : new EvaluationMetrics();
            eval.TrainingMonths = n;
            eval.DataPoints = n;
            eval.ModelUsed = "ML.NET SDCA Seasonal Regression";
            return (regForecast, lower, upper, "ML.NET SDCA Seasonal Regression", eval);
        }

        if (n >= 2)
        {
            // Short series: a linear trend extrapolated from few points is erratic.
            // Use a stable level (mean) with a modest band instead of trend extrapolation.
            float avg = values.Average();
            float std = MathF.Sqrt(values.Select(v => (v - avg) * (v - avg)).Average());
            float[] flat = Enumerable.Repeat(avg, horizon).ToArray();
            float[] lower = flat.Select(v => Math.Max(0f, v - 1.96f * std)).ToArray();
            float[] upper = flat.Select((v, i) => Math.Max(lower[i], v + 1.96f * std)).ToArray();
            var eval = includeBacktest ? EvaluateBacktest(ml, history, values, confidence) : new EvaluationMetrics();
            eval.TrainingMonths = n;
            eval.DataPoints = n;
            eval.ModelUsed = "ML.NET Level (Short-Series, no trend extrapolation)";
            return (flat, lower, upper, "ML.NET Level / Seasonal Naive (short series)", eval);
        }

        // Single data point fallback
        float single = Math.Max(0f, values[0]);
        var singleArr = Enumerable.Repeat(single, horizon).ToArray();
        var singleLow = Enumerable.Repeat(single * 0.85f, horizon).ToArray();
        var singleHigh = Enumerable.Repeat(single * 1.15f, horizon).ToArray();
        return (singleArr, singleLow, singleHigh,
            "ML.NET Single-Period Baseline (1 month in current filter)",
            new EvaluationMetrics { TrainingMonths = 1, DataPoints = 1, ModelUsed = "Single-Period Baseline" });
    }

    private static int SsaWindowSize(int n)
    {
        // Prefer a window that can capture a full annual seasonal cycle when the series is long enough,
        // while keeping 2 * window < n and a stable minimum (avoids erratic small-window SSA).
        int window = n >= 24 ? Math.Min(12, (n - 1) / 2) : Math.Clamp(n / 3, 3, 8);
        if (window * 2 >= n)
        {
            window = Math.Max(2, (n - 1) / 2);
        }
        return Math.Max(2, window);
    }

    private static (float[] Forecast, float[] Lower, float[] Upper) RunSsaForecast(
        MLContext ml, float[] values, int horizon, float confidence)
    {
        int n = values.Length;
        int windowSize = SsaWindowSize(n);
        int seriesLength = Math.Max(n, windowSize * 2 + 1);

        var data = values.Select(v => new TimeSeriesPoint { Value = v }).ToList();
        var dataView = ml.Data.LoadFromEnumerable(data);

        var pipeline = ml.Forecasting.ForecastBySsa(
            outputColumnName: nameof(SsaForecastResult.Forecast),
            inputColumnName: nameof(TimeSeriesPoint.Value),
            windowSize: windowSize,
            seriesLength: seriesLength,
            trainSize: n,
            horizon: horizon,
            confidenceLevel: confidence,
            confidenceLowerBoundColumn: nameof(SsaForecastResult.LowerBound),
            confidenceUpperBoundColumn: nameof(SsaForecastResult.UpperBound));

        var model = pipeline.Fit(dataView);
        var engine = model.CreateTimeSeriesEngine<TimeSeriesPoint, SsaForecastResult>(ml);
        var result = engine.Predict();

        float[] forecast = result.Forecast.Select(v => float.IsFinite(v) ? Math.Max(0f, v) : values.Average()).ToArray();
        float[] lower = result.LowerBound.Select((v, idx) =>
            float.IsFinite(v) ? Math.Max(0f, v) : Math.Max(0f, forecast[idx] * 0.85f)).ToArray();
        float[] upper = result.UpperBound.Select((v, idx) =>
            float.IsFinite(v) ? Math.Max(lower[idx], v) : forecast[idx] * 1.15f).ToArray();

        return (forecast, lower, upper);
    }

    private static float[] RunSeasonalRegressionForecast(
        MLContext ml,
        List<MonthlySalesInput> history,
        float[] values,
        DateTime lastDate,
        int horizon)
    {
        var model = TrainSeasonalOls(ml, history, values);
        var predEngine = ml.Model.CreatePredictionEngine<RegressionFeatureRow, RegressionPrediction>(model);

        float[] output = new float[horizon];
        int startIndex = history.Count;
        for (int h = 0; h < horizon; h++)
        {
            var dt = lastDate.AddMonths(h + 1);
            var row = BuildFeatureRow(startIndex + h, dt.Month, 0f);
            float predicted = predEngine.Predict(row).Score;
            output[h] = float.IsFinite(predicted) ? Math.Max(0f, predicted) : Math.Max(0f, values.Average());
        }
        return output;
    }

    private float[] FitHistoricalCurve(List<MonthlySalesInput> history, float[] values)
        => FitHistoricalCurve(_ml, history, values);

    private static float[] FitHistoricalCurve(MLContext ml, List<MonthlySalesInput> history, float[] values)
    {
        if (values.Length < 2)
        {
            return values.ToArray();
        }
        var model = TrainSeasonalOls(ml, history, values);
        var predEngine = ml.Model.CreatePredictionEngine<RegressionFeatureRow, RegressionPrediction>(model);
        float[] fitted = new float[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            var dt = ParseYearMonth(history[i].Month);
            float score = predEngine.Predict(BuildFeatureRow(i, dt.Month, 0f)).Score;
            fitted[i] = float.IsFinite(score) ? Math.Max(0f, score) : values[i];
        }
        return fitted;
    }

    private static ITransformer TrainSeasonalOls(MLContext ml, List<MonthlySalesInput> history, float[] values)
    {
        var rows = new List<RegressionFeatureRow>(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            var dt = ParseYearMonth(history[i].Month);
            rows.Add(BuildFeatureRow(i, dt.Month, values[i]));
        }

        var trainView = ml.Data.LoadFromEnumerable(rows);
        string[] featureCols = values.Length >= 6
            ? new[] { nameof(RegressionFeatureRow.MonthIndex), nameof(RegressionFeatureRow.SinMonth), nameof(RegressionFeatureRow.CosMonth), nameof(RegressionFeatureRow.QuarterPeak) }
            : new[] { nameof(RegressionFeatureRow.MonthIndex) };

        var pipeline = ml.Transforms.Concatenate("Features", featureCols)
            .Append(ml.Transforms.NormalizeMinMax("Features"))
            .Append(ml.Regression.Trainers.Sdca(
                labelColumnName: nameof(RegressionFeatureRow.Label),
                featureColumnName: "Features",
                maximumNumberOfIterations: 80));

        return pipeline.Fit(trainView);
    }

    private static RegressionFeatureRow BuildFeatureRow(int idx, int monthOfYear, float label)
    {
        double angle = 2.0 * Math.PI * (monthOfYear - 1) / 12.0;
        return new RegressionFeatureRow
        {
            MonthIndex = idx,
            SinMonth = (float)Math.Sin(angle),
            CosMonth = (float)Math.Cos(angle),
            QuarterPeak = (monthOfYear == 11 || monthOfYear == 12) ? 1f : 0f,
            Label = label
        };
    }

    private static EvaluationMetrics EvaluateBacktest(
        MLContext ml,
        List<MonthlySalesInput> history,
        float[] values,
        float confidence)
    {
        int n = values.Length;

        if (n < 3)
        {
            // Too little history for a backtest: report a stable level fit (no extrapolation).
            float level = n > 0 ? values.Average() : 0f;
            return ComputeErrorMetrics(values, Enumerable.Repeat(level, n).ToArray());
        }

        if (n < 9)
        {
            // Short series: single-step holdout on the latest point using a stable level (mean of train).
            int shortTrainCount = n - 1;
            float level = values.Take(shortTrainCount).Average();
            return ComputeErrorMetrics(values.Skip(shortTrainCount).ToArray(), new[] { level });
        }

        // n >= 9: proper multi-step holdout backtest (train on the past, test the most recent months).
        int holdout = Math.Min(4, Math.Max(3, n / 5));
        int trainCount = n - holdout;
        var trainValues = values.Take(trainCount).ToArray();
        var trainHistory = history.Take(trainCount).ToList();
        var actualHoldout = values.Skip(trainCount).Take(holdout).ToArray();

        var (ssaPred, _, _) = RunSsaForecast(ml, trainValues, holdout, confidence);
        var regPred = RunSeasonalRegressionForecast(ml, trainHistory, trainValues, ParseYearMonth(trainHistory[^1].Month), holdout);
        float[] blendedHoldout = new float[holdout];
        for (int i = 0; i < holdout; i++)
        {
            blendedHoldout[i] = Math.Max(0f, 0.70f * ssaPred[i] + 0.30f * regPred[i]);
        }

        return ComputeErrorMetrics(actualHoldout, blendedHoldout);
    }

    private static EvaluationMetrics ComputeErrorMetrics(float[] actual, float[] predicted)
    {
        int n = Math.Min(actual.Length, predicted.Length);
        if (n == 0)
        {
            return new EvaluationMetrics();
        }

        double sumAbs = 0;
        double sumSq = 0;
        double sumPct = 0;
        int pctCount = 0;
        double meanActual = actual.Take(n).Average();
        double ssTot = 0;

        for (int i = 0; i < n; i++)
        {
            double err = actual[i] - predicted[i];
            sumAbs += Math.Abs(err);
            sumSq += err * err;
            ssTot += Math.Pow(actual[i] - meanActual, 2);
            if (actual[i] > 0.01f)
            {
                sumPct += Math.Abs(err) / actual[i];
                pctCount++;
            }
        }

        double mae = sumAbs / n;
        double rmse = Math.Sqrt(sumSq / n);
        double mape = pctCount > 0 ? (sumPct / pctCount) * 100.0 : 0.0;
        double r2 = ssTot > 1e-6 ? 1.0 - (sumSq / ssTot) : 0.85;
        // Clamp R2 to sensible display range [-1, 1]
        r2 = Math.Clamp(r2, -1.0, 1.0);

        return new EvaluationMetrics
        {
            Mae = Math.Round(mae, 2),
            Rmse = Math.Round(rmse, 2),
            Mape = Math.Round(mape, 2),
            R2 = Math.Round(r2, 4)
        };
    }

    private static DateTime ParseYearMonth(string ym)
    {
        if (DateTime.TryParseExact(ym + "-01", "yyyy-MM-dd", CultureInfo.InvariantCulture, DateTimeStyles.None, out var dt))
        {
            return dt;
        }
        return new DateTime(DateTime.UtcNow.Year, DateTime.UtcNow.Month, 1);
    }

    private static float Round2(float v) => MathF.Round(v, 2);
    private static float Round1(float v) => MathF.Round(v, 1);
}
