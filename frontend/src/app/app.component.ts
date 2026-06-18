import { Component, ViewChild } from '@angular/core';
import { ChatWindowComponent } from './chat-window/chat-window.component';
import { ChatService } from './chat-service/chat.service';

@Component({
  selector: 'app-root',
  template: `
    <div class="app-shell">
      <h1>AI Customer Service</h1>
      <app-chat-window #chatWindow></app-chat-window>
      <app-input-bar
        [pending]="(chatService.pending$ | async) || false"
        (messageSent)="chatWindow.sendMessage($event)"
      ></app-input-bar>
    </div>
  `,
  styles: [`
    .app-shell { display: flex; flex-direction: column; height: 100vh; max-width: 800px; margin: 0 auto; }
    h1 { text-align: center; padding: 16px 0; }
  `],
})
export class AppComponent {
  constructor(readonly chatService: ChatService) {}
}
