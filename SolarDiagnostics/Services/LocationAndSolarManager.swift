//
//  LocationAndSolarManager.swift
//  SolarDiagnostics
//
//  Created by Sruthi Manoj on 6/2/26.
//


import Foundation
import CoreLocation
import Combine

class LocationAndSolarManager: NSObject, ObservableObject, CLLocationManagerDelegate {
    private let locationManager = CLLocationManager()
    
    @Published var irradiance: Double? // Scaled cleanly in kW/m²
    @Published var isLoading = false
    @Published var errorMessage: String?
    
    override init() {
        super.init()
        locationManager.delegate = self
        // 3km accuracy is perfect for regional solar irradiance tracking and saves device battery
        locationManager.desiredAccuracy = kCLLocationAccuracyThreeKilometers
    }
    
    func fetchLiveSolarData() {
        guard !isLoading else { return }
        isLoading = true
        errorMessage = nil
        
        let status = locationManager.authorizationStatus
        switch status {
        case .notDetermined:
            locationManager.requestWhenInUseAuthorization()
        case .restricted, .denied:
            isLoading = false
            errorMessage = "Location permissions denied. Using baseline defaults."
        case .authorizedAlways, .authorizedWhenInUse:
            locationManager.requestLocation() // Asynchronously pulls a single fast GPS coordinate
        @unknown default:
            break
        }
    }
    
    // CoreLocation Lifecycle Delegations
    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        if manager.authorizationStatus == .authorizedWhenInUse || manager.authorizationStatus == .authorizedAlways {
            locationManager.requestLocation()
        } else if manager.authorizationStatus == .denied {
            isLoading = false
            errorMessage = "Location access denied."
        }
    }
    
    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let location = locations.first else {
            isLoading = false
            return
        }
        fetchIrradianceFromAPI(lat: location.coordinate.latitude, lon: location.coordinate.longitude)
    }
    
    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        isLoading = false
        errorMessage = "GPS Error: \(error.localizedDescription)"
    }
    
    // Network Request Layout
    private func fetchIrradianceFromAPI(lat: Double, lon: Double) {
        let urlString = "https://api.open-meteo.com/v1/forecast?latitude=\(lat)&longitude=\(lon)&current=shortwave_radiation"
        guard let url = URL(string: urlString) else {
            isLoading = false
            return
        }
        
        URLSession.shared.dataTask(with: url) { [weak self] data, _, error in
            DispatchQueue.main.async {
                self?.isLoading = false
                if let error = error {
                    self?.errorMessage = "Network Error: \(error.localizedDescription)"
                    return
                }
                
                guard let data = data else { return }
                do {
                    let decodedData = try JSONDecoder().decode(OpenMeteoResponse.self, from: data)
                    // Convert W/m² to kW/m² to feed safely into CoreML
                    self?.irradiance = decodedData.current.shortwave_radiation / 1000.0
                } catch {
                    self?.errorMessage = "Failed parsing solar API payload."
                }
            }
        }.resume()
    }
}

// Minimal matching decoding structures
struct OpenMeteoResponse: Decodable {
    let current: CurrentMetrics
    
    struct CurrentMetrics: Decodable {
        let shortwave_radiation: Double
    }
}
