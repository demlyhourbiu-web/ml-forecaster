# Stage 1: Build and publish .NET 10 ML.NET web service
FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
WORKDIR /src

COPY Shopcart.MlForecaster.csproj ./
RUN dotnet restore

COPY . .
RUN dotnet publish Shopcart.MlForecaster.csproj -c Release -o /app/publish --no-restore

# Stage 2: ASP.NET Core 10 runtime with libgomp1 for ML.NET native binaries
FROM mcr.microsoft.com/dotnet/aspnet:10.0 AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /app/publish ./

ENV PORT=8080
EXPOSE 8080
ENTRYPOINT ["dotnet", "Shopcart.MlForecaster.dll"]
