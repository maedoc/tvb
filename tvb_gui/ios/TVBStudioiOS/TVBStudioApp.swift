//
//  TVBStudioApp.swift
//  TVBStudioiOS
//

import SwiftUI

@main
struct TVBStudioApp: App {
    @State private var store = TVBStore()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            MainTabView()
                .environment(store)
                .onChange(of: scenePhase) { _, newPhase in
                    store.handleScenePhaseChange(newPhase)
                }
        }
    }
}

private struct MainTabView: View {
    @Environment(TVBStore.self) private var store

    var body: some View {
        @Bindable var bindableStore = store
        ZStack(alignment: .bottom) {
            TabView(selection: $bindableStore.selectedTab) {
                DataTabView()
                    .tabItem { Label(AppTab.data.title, systemImage: AppTab.data.systemImage) }
                    .tag(AppTab.data)

                ModelTabView()
                    .tabItem { Label(AppTab.model.title, systemImage: AppTab.model.systemImage) }
                    .tag(AppTab.model)

                ExploreTabView()
                    .tabItem { Label(AppTab.explore.title, systemImage: AppTab.explore.systemImage) }
                    .tag(AppTab.explore)

                VisualizeTabView()
                    .tabItem { Label(AppTab.visualize.title, systemImage: AppTab.visualize.systemImage) }
                    .tag(AppTab.visualize)

                QueueTabView()
                    .tabItem { Label(AppTab.queue.title, systemImage: AppTab.queue.systemImage) }
                    .tag(AppTab.queue)
                    .badge(store.totalPendingJobs)
            }

            if let msg = store.toastMessage {
                HStack(spacing: 8) {
                    Image(systemName: store.toastIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                        .foregroundStyle(store.toastIsError ? .red : .green)
                    Text(msg)
                        .font(.caption.weight(.medium))
                        .lineLimit(2)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(.regularMaterial, in: Capsule())
                .shadow(color: .black.opacity(0.14), radius: 8, y: 4)
                .padding(.bottom, 62)
                .padding(.horizontal, 16)
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.spring(duration: 0.25), value: store.toastMessage)
    }
}
