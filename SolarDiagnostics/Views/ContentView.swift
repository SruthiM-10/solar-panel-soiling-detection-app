//
//  ContentView.swift
//  SolarDiagnostics
//
//  Created by Sruthi Manoj on 5/30/26.
//

import SwiftUI
import PhotosUI

struct ContentView: View {
    @State private var selectedItem: PhotosPickerItem? = nil
    @State private var selectedImage: UIImage? = nil
    @State private var result: PowerLossResult? = nil
    
    // Inject our automatic tracking manager
    @StateObject private var solarManager = LocationAndSolarManager()
    
    let inferenceManager = SolarInferenceManager()
    
    var body: some View {
        ZStack {
            // 1. App Background
            Color(UIColor.systemGroupedBackground)
                .ignoresSafeArea()
            
            VStack(spacing: 24) {
                
                // 2. Title and Description Header
                VStack(spacing: 8) {
                    Text("Solar Soiling Detection App")
                        .font(.largeTitle)
                        .fontWeight(.bold)
                        .foregroundColor(.primary)
                    
                    Text("Evaluate PV panel imagery to estimate continuous soiling degradation and power loss.")
                        .font(.subheadline)
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 32)
                }
                .padding(.top, 20)
                
                // NEW: Dynamic Irradiance / Location Status Bar
                HStack(spacing: 12) {
                    if solarManager.isLoading {
                        ProgressView()
                            .scaleEffect(0.8)
                        Text("Locating & pulling solar tracking telemetry...")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    } else if let errorMsg = solarManager.errorMessage {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundColor(.orange)
                        Text(errorMsg)
                            .font(.caption)
                            .foregroundColor(.secondary)
                    } else if let liveValue = solarManager.irradiance {
                        Image(systemName: "sun.max.fill")
                            .foregroundColor(.orange)
                        Text("Live Local Irradiance: \(String(format: "%.3f", liveValue)) kW/m²")
                            .font(.system(size: 13))
                            .fontWeight(.bold)
                    } else {
                        Image(systemName: "location.slash")
                            .foregroundColor(.secondary)
                        Text("Weather context unavailable. Using 0.420 baseline.")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                    
                    Spacer()
                    
                    // Manual reload action
                    Button(action: { solarManager.fetchLiveSolarData() }) {
                        Image(systemName: "arrow.clockwise.circle.fill")
                            .font(.title3)
                            .foregroundColor(.blue)
                    }
                }
                .padding()
                .background(Color(UIColor.secondarySystemGroupedBackground))
                .cornerRadius(12)
                .padding(.horizontal)
                
                Spacer()
                
                // 3. Image Viewer or Empty State
                if let image = selectedImage {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(maxHeight: 300)
                        .cornerRadius(12)
                        .shadow(color: Color.black.opacity(0.1), radius: 8, x: 0, y: 4)
                        .padding(.horizontal)
                } else {
                    VStack(spacing: 16) {
                        Image(systemName: "sun.max.trianglebadge.exclamationmark")
                            .font(.system(size: 50))
                            .foregroundColor(.blue.opacity(0.7))
                        Text("No Panel Selected")
                            .font(.headline)
                            .foregroundColor(.secondary)
                    }
                    .frame(maxWidth: .infinity)
                    .frame(height: 300)
                    .background(Color(UIColor.secondarySystemGroupedBackground))
                    .cornerRadius(12)
                    .shadow(color: Color.black.opacity(0.05), radius: 5, x: 0, y: 2)
                    .padding(.horizontal)
                }
                
                Spacer()
                
                // Results Section
                if let res = result {
                    VStack(spacing: 15) {
                        Text("Degradation Estimate (% of predicted power loss)")
                            .font(.caption).bold().textCase(.uppercase)
                            .foregroundColor(.secondary)
                        
                        Text("\(String(format: "%.1f", res.powerLossPercentage))%")
                            .font(.system(size: 50, weight: .bold, design: .rounded))
                            .foregroundColor(.blue)
                        
                        HStack {
                            VStack {
                                Text("Lower Bound").font(.caption2).foregroundColor(.secondary)
                                Text("\(String(format: "%.1f", res.lowerBound))%").bold()
                            }
                            Spacer()
                            VStack {
                                Text("Upper Bound").font(.caption2).foregroundColor(.secondary)
                                Text("\(String(format: "%.1f", res.upperBound))%").bold()
                            }
                        }
                        .padding()
                        .background(Color(UIColor.secondarySystemGroupedBackground))
                        .cornerRadius(8)
                    }
                    .padding()
                    .background(RoundedRectangle(cornerRadius: 15).stroke(Color.blue.opacity(0.5), lineWidth: 2))
                    .background(Color(UIColor.systemBackground).cornerRadius(15))
                    .padding(.horizontal)
                }
                
                // Inspect Panel Button
                PhotosPicker(selection: $selectedItem, matching: .images, photoLibrary: .shared()) {
                    HStack {
                        Image(systemName: "camera.viewfinder")
                            .font(.headline)
                        Text("Inspect Panel")
                            .font(.headline)
                    }
                    .foregroundColor(.white)
                    .padding()
                    .frame(maxWidth: .infinity)
                    .background(Color.blue)
                    .cornerRadius(12)
                    .shadow(color: .blue.opacity(0.3), radius: 5, x: 0, y: 3)
                }
                .padding(.horizontal)
                .padding(.bottom, 10)
                .onChange(of: selectedItem) { _, newItem in
                    Task {
                        if let data = try? await newItem?.loadTransferable(type: Data.self),
                           let uiImage = UIImage(data: data) {
                            await MainActor.run {
                                self.selectedImage = uiImage
                                runInference()
                            }
                        }
                    }
                }
            }
        }
        // NEW: Triggers automatic diagnostic queries when the app layout renders
        .onAppear {
            solarManager.fetchLiveSolarData()
        }
    }
    
    func runInference() {
        guard let image = selectedImage else { return }
        let calendar = Calendar.current
        let hour = Double(calendar.component(.hour, from: Date()))
        
        // REFACTOR: Use the API's live value if available. Fallback cleanly to 0.420 if still loading.
        let currentIrradiance = solarManager.irradiance ?? 0.420
        
        inferenceManager.classify(image: image, hour: hour, irradiance: currentIrradiance) { res in
            DispatchQueue.main.async {
                self.result = res
            }
        }
    }
}
