import { Component, EventEmitter, Input, OnInit, Output } from '@angular/core';
import { FormControl, Validators } from '@angular/forms';

@Component({
  selector: 'app-input-bar',
  template: `
    <div class="input-bar">
      <textarea
        [formControl]="messageControl"
        placeholder="Type your message..."
        (keydown.enter)="$event.preventDefault(); submit()"
        rows="2"
      ></textarea>
      <span class="char-count" [class.over]="messageControl.hasError('maxlength')">
        {{ messageControl.value?.length || 0 }} / 2000
      </span>
      <button
        [disabled]="messageControl.invalid || pending"
        (click)="submit()"
      >Send</button>
    </div>
  `,
  styles: [`
    .input-bar { display: flex; align-items: flex-end; gap: 8px; padding: 8px; }
    textarea { flex: 1; resize: none; }
    .char-count { font-size: 12px; color: #888; }
    .char-count.over { color: red; }
  `],
})
export class InputBarComponent implements OnInit {
  @Input() pending = false;
  @Output() messageSent = new EventEmitter<string>();

  messageControl = new FormControl('', [Validators.maxLength(2000)]);

  ngOnInit(): void {}

  submit(): void {
    if (this.messageControl.invalid || this.pending) return;
    const value = (this.messageControl.value || '').trim();
    if (!value) return;
    this.messageSent.emit(value);
    this.messageControl.reset('');
  }
}
